"""Gemini backed evaluator that scores a draft reply before the visitor sees it.

A separate model from a separate vendor grades the draft, which keeps the check
independent of the model that wrote it. Gemini is reached through its OpenAI
compatible endpoint so the same structured output call works for both.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from career_agent.prompts import EVALUATOR

load_dotenv(override=True)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_MODEL = "gemini-2.5-flash"
FALLBACK_MODEL = "gpt-4o-mini"

PASS_MARK = 7


class Evaluation(BaseModel):
    """The evaluator's verdict on one draft reply."""

    score: int = Field(description="Quality of the reply from 1 to 10")
    grounded: bool = Field(description="True when every factual claim is supported by the evidence")
    is_acceptable: bool = Field(description="True when the reply can be sent to the visitor as is")
    feedback: str = Field(description="What to fix, addressed to the chatbot that wrote the reply")


def evaluator_model() -> tuple[AsyncOpenAI, str]:
    """Use Gemini when a key is configured, otherwise fall back to OpenAI.

    The fallback keeps the loop working on a machine without a Google key. It is
    a weaker check, since the writer and the grader are then the same vendor.
    """
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if google_api_key:
        return AsyncOpenAI(api_key=google_api_key, base_url=GEMINI_BASE_URL), GEMINI_MODEL
    return AsyncOpenAI(), FALLBACK_MODEL


def evaluator_user_prompt(question: str, evidence: str, reply: str, history: list[dict]) -> str:
    transcript = "\n".join(f"{turn['role']}: {turn['content']}" for turn in history[-6:])
    return (
        f"## Conversation so far\n{transcript or 'This is the first turn.'}\n\n"
        f"## Visitor's question\n{question}\n\n"
        f"## Evidence the chatbot retrieved\n{evidence or 'No passages were retrieved.'}\n\n"
        f"## Draft reply awaiting your verdict\n{reply}\n\n"
        "Score the draft, decide whether it is grounded, and write feedback the chatbot can act on."
    )


async def evaluate(question: str, evidence: str, reply: str, history: list[dict] | None = None) -> tuple[Evaluation, str]:
    """Grade one draft. Returns the verdict and the model that produced it."""
    client, model = evaluator_model()
    messages = [
        {"role": "system", "content": EVALUATOR},
        {"role": "user", "content": evaluator_user_prompt(question, evidence, reply, history or [])},
    ]
    response = await client.beta.chat.completions.parse(
        model=model, messages=messages, response_format=Evaluation
    )
    verdict = response.choices[0].message.parsed
    if verdict is None:
        # Treat an unparseable verdict as a pass rather than blocking the reply,
        # but log it as a zero so score_report.py surfaces the evaluator failing.
        return Evaluation(score=0, grounded=True, is_acceptable=True, feedback="Evaluator returned no verdict."), model

    # The evaluator sometimes marks a low score acceptable anyway. The rule in the
    # prompt is the contract, so enforce it here rather than trusting the flag.
    verdict.is_acceptable = verdict.is_acceptable and verdict.grounded and verdict.score >= PASS_MARK
    return verdict, model
