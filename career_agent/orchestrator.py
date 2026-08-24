"""The async workflow that turns a visitor's question into a checked reply.

Three agents, one loop:

  research   pulls passages out of the ChromaDB index through the MCP server,
             concurrently with a lookup of what earlier turns recorded
  respond    writes the reply in character, with the recording and memory tools
  evaluate   grades the draft on a separate model and either passes it or sends
             feedback back into the responder for another attempt

Every attempt, passed or failed, is written to logs/evaluations.jsonl.
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass, field

from agents import Agent, Runner, trace
from agents.mcp import MCPServerStdio
from pydantic import BaseModel, Field

from career_agent import memory_store, scorelog
from career_agent.evaluation import Evaluation, evaluate
from career_agent.paths import ROOT
from career_agent.prompts import RESEARCHER, RESPONDER

RESPONDER_MODEL = "gpt-4o-mini"
RESEARCHER_MODEL = "gpt-4o-mini"
MAX_ATTEMPTS = 3

PROFILE_SERVER = {
    "command": sys.executable,
    "args": ["-m", "career_agent.profile_server"],
    "cwd": str(ROOT),
}


class ResearchBrief(BaseModel):
    """What the research agent hands to the responder."""

    evidence: list[str] = Field(default_factory=list, description="Passages that bear on the question, each with its id")
    gaps: str = Field(default="", description="What the question asks for that the passages do not cover")

    def as_text(self) -> str:
        lines = list(self.evidence) or ["No passages were retrieved."]
        if self.gaps.strip():
            lines.append(f"Not covered by the profile documents: {self.gaps.strip()}")
        return "\n\n".join(lines)


@dataclass
class Answer:
    """A finished reply plus the trail that produced it."""

    reply: str
    evidence: str
    attempts: int
    evaluations: list[Evaluation] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.evaluations) and self.evaluations[-1].is_acceptable


def responder_prompt(question: str, brief: str, notes: str, history: list[dict]) -> str:
    transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history[-6:])
    return (
        f"## Conversation so far\n{transcript or 'This is the first turn.'}\n\n"
        f"## What we know about this visitor\n{notes or 'Nothing recorded yet.'}\n\n"
        f"## Research brief\n{brief}\n\n"
        f"## The visitor just asked\n{question}\n\n"
        "Reply as Rhutam, using only what the brief supports."
    )


def retry_prompt(previous: str, verdict: Evaluation) -> str:
    return (
        f"\n\n## Your previous attempt was rejected\n{previous}\n\n"
        f"## Why it was rejected (score {verdict.score}/10, grounded={verdict.grounded})\n"
        f"{verdict.feedback}\n\n"
        "Write the reply again, fixing exactly that. Do not mention this rejection to the visitor."
    )


class CareerAgent:
    """Holds the MCP connection open across turns of one conversation."""

    def __init__(self, max_attempts: int = MAX_ATTEMPTS):
        self.max_attempts = max_attempts
        self._stack = AsyncExitStack()
        self._mcp: MCPServerStdio | None = None

    async def __aenter__(self) -> "CareerAgent":
        self._mcp = await self._stack.enter_async_context(
            MCPServerStdio(params=PROFILE_SERVER, client_session_timeout_seconds=60, cache_tools_list=True)
        )
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self._stack.aclose()
        self._mcp = None

    @property
    def mcp_servers(self) -> list[MCPServerStdio]:
        if self._mcp is None:
            raise RuntimeError("Use CareerAgent inside an async with block")
        return [self._mcp]

    async def research(self, question: str, history: list[dict]) -> ResearchBrief:
        agent = Agent(
            name="Researcher",
            instructions=RESEARCHER,
            model=RESEARCHER_MODEL,
            mcp_servers=self.mcp_servers,
            output_type=ResearchBrief,
        )
        transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history[-4:])
        result = await Runner.run(
            agent,
            f"Conversation so far:\n{transcript or 'none'}\n\nQuestion to research: {question}",
            max_turns=8,
        )
        return result.final_output

    async def answer(self, question: str, history: list[dict] | None = None) -> Answer:
        history = history or []

        # Retrieval and visitor memory do not depend on each other, so gather them.
        brief, notes = await asyncio.gather(
            self.research(question, history),
            asyncio.to_thread(memory_store.recall, question),
        )
        evidence = brief.as_text()
        notes_text = "\n".join(str(note) for note in notes)

        responder = Agent(
            name="Rhutam",
            instructions=RESPONDER,
            model=RESPONDER_MODEL,
            mcp_servers=self.mcp_servers,
        )

        prompt = responder_prompt(question, evidence, notes_text, history)
        run_id = uuid.uuid4().hex[:12]
        verdicts: list[Evaluation] = []
        reply = ""

        for attempt in range(1, self.max_attempts + 1):
            result = await Runner.run(responder, prompt, max_turns=8)
            reply = result.final_output
            verdict, evaluator_model = await evaluate(question, evidence, reply, history)
            verdicts.append(verdict)

            scorelog.record(
                {
                    "run_id": run_id,
                    "question": question,
                    "attempt": attempt,
                    "score": verdict.score,
                    "grounded": verdict.grounded,
                    "is_acceptable": verdict.is_acceptable,
                    "feedback": verdict.feedback,
                    "evaluator_model": evaluator_model,
                    "responder_model": RESPONDER_MODEL,
                    "runtime": "agents_sdk",
                    "evidence_passages": len(brief.evidence),
                    "retrieval_gap": bool(brief.gaps.strip()),
                    "reply": reply,
                }
            )

            if verdict.is_acceptable:
                break
            prompt = responder_prompt(question, evidence, notes_text, history) + retry_prompt(reply, verdict)

        return Answer(reply=reply, evidence=evidence, attempts=len(verdicts), evaluations=verdicts)


async def ask(question: str, history: list[dict] | None = None) -> Answer:
    """One shot helper for scripts and notebooks."""
    with trace("Career agent"):
        async with CareerAgent() as agent:
            return await agent.answer(question, history)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What machine learning work has Rhutam actually shipped?"
    answer = asyncio.run(ask(question))
    print(f"\n{answer.reply}\n")
    for index, verdict in enumerate(answer.evaluations, start=1):
        print(f"attempt {index}: score {verdict.score}/10 grounded={verdict.grounded} -> {verdict.feedback}")
