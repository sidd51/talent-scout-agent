"""Configuration and LLM factory.

Design decision: every LLM call goes through `structured()` or `tool_llm()`, which wrap
the primary model (Gemini) with automatic retries and a fallback model (Groq). If Gemini
returns malformed structured output or is rate limited, the same call is retried, then
re-sent to the fallback model. Nodes never deal with provider details.
"""
from __future__ import annotations

import os
from typing import Type, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

# ---- Tunable thresholds (all in one place so they are easy to explain and change) ----
MAX_CLARIFY_ROUNDS = 2      # after 2 rounds of questions, proceed with stated assumptions
MAX_FETCH_RETRIES = 2       # "broaden the search ... at most twice" (spec)
MIN_RELEVANT_POSTINGS = 30  # below this the market picture is too thin -> broaden
MAX_POSTINGS = 300          # hard cap on postings we analyse (API quota + cost)
BATCH_SIZE = 50             # postings per LLM analysis call (well inside context window)
MAX_PARALLEL_BATCHES = 4    # concurrency cap for Send fan-out (free-tier rate limits)

# Confidence thresholds: number of postings that back an insight.
HIGH_CONFIDENCE_MIN = 30
MEDIUM_CONFIDENCE_MIN = 10

GEMINI_MODEL = os.getenv("SCOUT_GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("SCOUT_GROQ_MODEL", "llama-3.3-70b-versatile")

ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
USE_CACHE = os.getenv("SCOUT_CACHE", "1") == "1"

T = TypeVar("T", bound=BaseModel)


def _models():
    """Return (primary, fallback) chat models based on which keys are present."""
    models = []
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        models.append(
            ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                temperature=0,
                max_retries=2,
                timeout=90,
                google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            )
        )
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq

        models.append(ChatGroq(model=GROQ_MODEL, temperature=0, max_retries=2, timeout=90))
    if not models:
        raise RuntimeError("No LLM key found. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env")
    return models[0], models[1:]


def structured(schema: Type[T]):
    """LLM runnable that returns a validated `schema` instance (never free text).

    with_structured_output -> the provider's native JSON/function-calling mode, parsed
    into the Pydantic model. with_retry -> re-ask on malformed output / transient errors.
    with_fallbacks -> if the primary still fails, try the fallback provider.
    """
    primary, fallbacks = _models()

    def build(m):
        return m.with_structured_output(schema).with_retry(stop_after_attempt=2)

    runnable = build(primary)
    if fallbacks:
        runnable = runnable.with_fallbacks([build(f) for f in fallbacks])
    return runnable


def tool_llm(tools: list):
    """LLM with tools bound: the model decides which tool calls to make and with what args."""
    primary, fallbacks = _models()
    runnable = primary.bind_tools(tools).with_retry(stop_after_attempt=2)
    if fallbacks:
        runnable = runnable.with_fallbacks([f.bind_tools(tools) for f in fallbacks])
    return runnable
