"""Gradio chat interface over the career agent.

Run:  uv run python -m career_agent.app
"""

from __future__ import annotations

import asyncio

import gradio as gr
from agents import trace

from career_agent import knowledge
from career_agent.orchestrator import CareerAgent

_agent: CareerAgent | None = None
_lock = asyncio.Lock()


async def session() -> CareerAgent:
    """One MCP backed agent for the life of the process, started on first use."""
    global _agent
    async with _lock:
        if _agent is None:
            _agent = await CareerAgent().__aenter__()
    return _agent


async def chat(message: str, history: list[dict]) -> str:
    agent = await session()
    with trace("Career agent"):
        answer = await agent.answer(message, history)
    if not answer.passed:
        print(f"Sent after {answer.attempts} attempts without passing the evaluator", flush=True)
    return answer.reply


if __name__ == "__main__":
    print(f"Profile index holds {knowledge.ensure_index()} chunks")
    gr.ChatInterface(chat, type="messages", title="Ask about Rhutam Mahajan").launch()
