"""Adzuna Jobs API client, exposed to the model as a LangChain tool.

Robustness decisions:
- timeout on every request; retry with exponential backoff on 429 / 5xx / network errors
- the tool NEVER raises: on final failure it returns an error string to the model and an
  empty artifact, so one bad call cannot crash the run
- response_format="content_and_artifact": the model sees a short text summary (cheap on
  tokens); the full posting list travels as the ToolMessage *artifact* for the graph to use
- optional 24h disk cache: the free tier allows 250 calls/day, and caching makes reruns
  reproducible
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from langchain_core.tools import tool

from . import config

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PAGE_SIZE = 50
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "adzuna"
CACHE_TTL_S = 24 * 3600

CURRENCY_BY_COUNTRY = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL",
    "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "in": "INR",
    "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD",
    "za": "ZAR",
}


class JobsAPIError(Exception):
    pass


def _cache_get(key: str) -> Optional[dict]:
    if not config.USE_CACHE:
        return None
    p = CACHE_DIR / f"{key}.json"
    if p.exists() and time.time() - p.stat().st_mtime < CACHE_TTL_S:
        return json.loads(p.read_text())
    return None


def _cache_put(key: str, data: dict) -> None:
    if config.USE_CACHE:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(data))


def fetch_page(country: str, page: int, params: dict, max_attempts: int = 4) -> dict:
    """One Adzuna page, with retry + exponential backoff on retryable failures."""
    if not (config.ADZUNA_APP_ID and config.ADZUNA_APP_KEY):
        raise JobsAPIError("Adzuna credentials missing (ADZUNA_APP_ID / ADZUNA_APP_KEY).")

    key = hashlib.sha1(json.dumps([country, page, params], sort_keys=True).encode()).hexdigest()
    if (cached := _cache_get(key)) is not None:
        return cached

    query = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "results_per_page": PAGE_SIZE,
        "content-type": "application/json",
        **params,
    }
    url = BASE_URL.format(country=country, page=page)
    delay = 2.0
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            r = httpx.get(url, params=query, timeout=20)
            if r.status_code == 200:
                data = r.json()
                _cache_put(key, data)
                return data
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 500, 502, 503, 504):
                break  # 400/401/404 will not fix themselves; fail fast
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < max_attempts:
            time.sleep(delay)
            delay *= 2
    raise JobsAPIError(last_err)


def _clean_url(url: str | None) -> str:
    """Drop utm_* params: Adzuna embeds the account's app_id as utm_source in redirect URLs."""
    if not url:
        return ""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def _slim(job: dict, country: str) -> dict:
    """Keep only the fields we use; flatten nested objects."""
    return {
        "id": str(job.get("id", "")),
        "title": (job.get("title") or "").strip(),
        "company": ((job.get("company") or {}).get("display_name") or "Unknown").strip(),
        "location": (job.get("location") or {}).get("display_name") or "",
        "created": job.get("created"),
        "description": (job.get("description") or "")[:600],
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        # Adzuna fills salary with its own *estimate* when the ad has none. "1" = estimated.
        "salary_is_predicted": str(job.get("salary_is_predicted", "0")) == "1",
        "contract_time": job.get("contract_time"),
        "contract_type": job.get("contract_type"),
        "url": _clean_url(job.get("redirect_url")),
        "currency": CURRENCY_BY_COUNTRY.get(country, "UNKNOWN"),
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    title: str,
    country_code: str,
    location: str = "",
    max_days_old: int = 30,
    max_results: int = 100,
) -> tuple[str, list[dict]]:
    """Search real, live job postings on Adzuna.

    Args:
        title: Job title to search for in posting titles, e.g. "Data Analyst".
        country_code: Two-letter Adzuna country code, e.g. "in", "us", "gb".
        location: City, state or region (Adzuna 'where'). Empty string = whole country.
        max_days_old: Only postings from the last N days (7-90).
        max_results: How many postings to fetch for this title (50-150).
    """
    country = country_code.lower().strip()
    max_results = max(PAGE_SIZE, min(int(max_results), 150))
    params = {"what": title, "title_only": title, "max_days_old": int(max_days_old)}
    if location:
        params["where"] = location

    jobs: list[dict] = []
    total = 0
    pages = -(-max_results // PAGE_SIZE)
    try:
        for page in range(1, pages + 1):
            data = fetch_page(country, page, params)
            total = data.get("count", 0)
            results = data.get("results", [])
            jobs.extend(_slim(j, country) for j in results)
            if len(results) < PAGE_SIZE:
                break
    except JobsAPIError as e:
        if not jobs:
            return f"ERROR searching '{title}' in '{location or country}': {e}", []
        # partial success: keep what we got and tell the model
        return (
            f"Partial: got {len(jobs)} postings for '{title}' before an error ({e}).",
            jobs,
        )
    return (
        f"Found {total} matching postings for '{title}' in '{location or country.upper()}' "
        f"(last {max_days_old} days); fetched {len(jobs)}.",
        jobs,
    )
