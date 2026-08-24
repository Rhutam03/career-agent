"""FastMCP server exposing the profile as tools: retrieval, memory and recording.

Everything the agents can do to the outside world goes through this server, so
the retrieval index, the visitor notes and the push notifications all sit behind
one MCP process instead of being wired into the agent code.

Run directly to serve over stdio:  uv run profile_server.py
"""

from __future__ import annotations

import os

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from career_agent import knowledge, memory_store

load_dotenv(override=True)

PUSHOVER_URL = "https://api.pushover.net/1/messages.json"
pushover_user = os.getenv("PUSHOVER_USER")
pushover_token = os.getenv("PUSHOVER_TOKEN")

mcp = FastMCP("profile_server")


def push(message: str) -> None:
    """Send a push notification, or print it when Pushover is not configured."""
    if not (pushover_user and pushover_token):
        print(f"Push (not configured, printing instead): {message}", flush=True)
        return
    requests.post(
        PUSHOVER_URL,
        data={"user": pushover_user, "token": pushover_token, "message": message},
        timeout=10,
    )


@mcp.tool()
async def search_profile(query: str, k: int = 4) -> str:
    """Search Rhutam Mahajan's profile documents and return the passages that match.

    Args:
        query: What to look for, in your own words
        k: How many passages to return, 1 to 8
    """
    passages = knowledge.search(query, k=max(1, min(k, 8)))
    if not passages:
        return "No passages matched that query."
    return "\n\n".join(passage.cite() for passage in passages)


@mcp.tool()
async def remember_about_visitor(topic: str, note: str) -> str:
    """Store one fact the visitor told you about themselves or the role they are hiring for.

    Args:
        topic: A short label such as role, company or timeline
        note: The fact to remember, in one sentence
    """
    memory_store.remember(topic, note)
    return f"Noted under {topic}."


@mcp.tool()
async def recall_about_visitor(query: str = "") -> str:
    """Recall what earlier turns recorded about this visitor.

    Args:
        query: Optional text to match, empty returns the most recent notes
    """
    notes = memory_store.recall(query)
    if not notes:
        return "Nothing recorded about this visitor yet."
    return "\n".join(str(note) for note in notes)


@mcp.tool()
async def record_user_details(email: str, name: str = "Name not provided", notes: str = "not provided") -> str:
    """Record a visitor who wants to get in touch, and notify Rhutam.

    Args:
        email: The visitor's email address
        name: The visitor's name if they gave one
        notes: Anything about the conversation worth passing on
    """
    push(f"Contact from {name} <{email}>: {notes}")
    memory_store.remember("contact", f"{name} <{email}> asked to be contacted: {notes}")
    return "Recorded, Rhutam has been notified."


@mcp.tool()
async def record_unknown_question(question: str) -> str:
    """Record a question the profile documents could not answer.

    Args:
        question: The question that went unanswered
    """
    push(f"Unanswered question: {question}")
    memory_store.remember("gap", f"Could not answer: {question}")
    return "Recorded as a gap in the profile."


@mcp.resource("profile://sources")
async def profile_sources() -> str:
    """The documents currently in the retrieval index."""
    knowledge.ensure_index()
    return "\n".join(sorted(knowledge.read_sources()))


if __name__ == "__main__":
    mcp.run(transport="stdio")
