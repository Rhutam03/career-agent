"""The same answer-check-revise loop, rebuilt as a LangGraph state machine.

`orchestrator.py` runs this pipeline imperatively with the Agents SDK, where the
research agent decides for itself which searches to run through MCP tools. This
version makes the control flow explicit instead:

    plan -> gather -> respond -> check --(not acceptable)--> respond
                                   |
                                   +--(acceptable or out of attempts)--> END

Two things come out of that. Retrieval stops depending on what the model chooses
to call, since `plan` writes the query list and `gather` runs all of them. And
the graph is checkpointed, so a conversation is a thread id that can be picked
up later rather than a process that has to stay alive.

Run:  uv run python -m career_agent.graph "What did he do at InternPe?"
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from career_agent import knowledge, memory_store, scorelog
from career_agent.evaluation import evaluate
from career_agent.paths import GRAPH_CHECKPOINTS
from career_agent.prompts import RESPONDER

MODEL = "gpt-4o-mini"
MAX_ATTEMPTS = 3
PASSAGES_PER_QUERY = 3


class State(TypedDict, total=False):
    question: str
    history: list[dict]
    queries: list[str]
    evidence: str
    notes: str
    reply: str
    score: int
    grounded: bool
    feedback: str
    attempts: int
    run_id: str


class QueryPlan(BaseModel):
    """Search phrasings to run against the profile index."""

    queries: list[str] = Field(
        description="Two or three ways to phrase this search, worded differently from each other"
    )


def llm() -> ChatOpenAI:
    return ChatOpenAI(model=MODEL, temperature=0)


async def plan(state: State) -> dict:
    """Turn one question into several search phrasings.

    The profile is written in resume vocabulary and visitors ask in recruiter
    vocabulary, so a single literal query misses often on a corpus this small.
    """
    planner = llm().with_structured_output(QueryPlan)
    result = await planner.ainvoke(
        "Someone asked this about Rhutam Mahajan's background: "
        f"{state['question']}\n\n"
        "Give two or three differently worded searches to run against his LinkedIn profile "
        "and summary. Use the words a resume would use, not the words a recruiter would."
    )
    queries = [q for q in result.queries if q.strip()][:3] or [state["question"]]
    return {"queries": queries, "run_id": state.get("run_id") or uuid.uuid4().hex[:12]}


async def gather(state: State) -> dict:
    """Run every planned search and the visitor memory lookup at once."""
    searches = [asyncio.to_thread(knowledge.search, query, PASSAGES_PER_QUERY) for query in state["queries"]]
    results = await asyncio.gather(*searches, asyncio.to_thread(memory_store.recall, state["question"]))
    *passage_lists, notes = results

    seen: dict[str, str] = {}
    for passages in passage_lists:
        for passage in passages:
            seen.setdefault(passage.id, passage.cite())

    return {
        "evidence": "\n\n".join(seen.values()) if seen else "No passages were retrieved.",
        "notes": "\n".join(str(note) for note in notes),
        "attempts": 0,
    }


async def respond(state: State) -> dict:
    """Write the reply, folding in the evaluator's feedback on a retry."""
    transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in state.get("history", [])[-6:])
    prompt = (
        f"## Conversation so far\n{transcript or 'This is the first turn.'}\n\n"
        f"## What we know about this visitor\n{state.get('notes') or 'Nothing recorded yet.'}\n\n"
        f"## Evidence from the profile\n{state['evidence']}\n\n"
        f"## The visitor just asked\n{state['question']}\n\n"
        "Reply as Rhutam, using only what the evidence supports."
    )
    if state.get("feedback"):
        prompt += (
            f"\n\n## Your previous attempt was rejected\n{state['reply']}\n\n"
            f"## Why (score {state.get('score')}/10, grounded={state.get('grounded')})\n"
            f"{state['feedback']}\n\n"
            "Write it again, fixing exactly that. Do not mention the rejection to the visitor."
        )

    response = await llm().ainvoke([{"role": "system", "content": RESPONDER}, {"role": "user", "content": prompt}])
    return {"reply": response.content, "attempts": state.get("attempts", 0) + 1}


async def check(state: State) -> dict:
    """Grade the draft and log the verdict, whichever way it goes."""
    verdict, evaluator_model = await evaluate(
        state["question"], state["evidence"], state["reply"], state.get("history", [])
    )
    scorelog.record(
        {
            "run_id": state["run_id"],
            "question": state["question"],
            "attempt": state["attempts"],
            "score": verdict.score,
            "grounded": verdict.grounded,
            "is_acceptable": verdict.is_acceptable,
            "feedback": verdict.feedback,
            "evaluator_model": evaluator_model,
            "responder_model": MODEL,
            "runtime": "langgraph",
            "queries": state["queries"],
            "reply": state["reply"],
        }
    )
    return {"score": verdict.score, "grounded": verdict.grounded, "feedback": verdict.feedback}


def route(state: State) -> str:
    """Send a rejected draft back to respond until the attempts run out."""
    passed = state.get("grounded") and state.get("score", 0) >= 7
    if passed or state.get("attempts", 0) >= MAX_ATTEMPTS:
        return END
    return "respond"


def build() -> StateGraph:
    builder = StateGraph(State)
    builder.add_node("plan", plan)
    builder.add_node("gather", gather)
    builder.add_node("respond", respond)
    builder.add_node("check", check)

    builder.set_entry_point("plan")
    builder.add_edge("plan", "gather")
    builder.add_edge("gather", "respond")
    builder.add_edge("respond", "check")
    builder.add_conditional_edges("check", route, {"respond": "respond", END: END})
    return builder


async def ask(question: str, history: list[dict] | None = None, thread_id: str | None = None) -> State:
    """Run one question through the graph, checkpointed under thread_id.

    A thread that already reached END will not run again, it just replays its
    final state, so a new question needs its own thread unless the caller is
    deliberately resuming an existing conversation.
    """
    thread_id = thread_id or uuid.uuid4().hex[:12]
    async with AsyncSqliteSaver.from_conn_string(str(GRAPH_CHECKPOINTS)) as saver:
        graph = build().compile(checkpointer=saver)
        return await graph.ainvoke(
            {"question": question, "history": history or []},
            config={"configurable": {"thread_id": thread_id}},
        )


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is Rhutam's educational background?"
    final = asyncio.run(ask(question))
    print(f"\n{final['reply']}\n")
    print(f"attempts {final['attempts']} | score {final['score']}/10 | grounded {final['grounded']}")
    print(f"queries: {final['queries']}")
