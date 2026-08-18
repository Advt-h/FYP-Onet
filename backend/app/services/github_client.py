import logging
import os
import re

import requests

logger = logging.getLogger("app.services.github_client")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

GITHUB_API_BASE = "https://api.github.com"
GITHUB_TOKEN_ENV_VAR = "GITHUB_TOKEN"
REQUEST_TIMEOUT = 10

# Bounds worst-case pipeline latency (one HTTP round-trip per README), not
# rate-limit fear -- a PAT's 5,000/hour budget comfortably covers even very
# prolific users (see this module's own rate-limit numbers below). Sorted by
# most-recently-pushed first, so the cap is a recency bias, not an arbitrary
# truncation -- a user's most active repos are the most representative of
# their current skills anyway.
MAX_REPOS_TO_PROCESS = 20

# Confirmed against GitHub's own current REST API docs (not assumed):
# unauthenticated requests are capped at 60/hour; a personal access token
# raises that to 5,000/hour. For a user with R repos, a full fetch costs
# roughly 1 (list) + R (one README call per repo) -- unauthenticated, any
# user with more than ~59 repos exhausts the limit in a single fetch, which
# is not a rare edge case once forks are included by default. This module
# requires a server-side PAT (GITHUB_TOKEN) for that reason; it still works
# unauthenticated (e.g. in tests against a small, stable account) but that
# mode is not meant for real user traffic.


def _headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv(GITHUB_TOKEN_ENV_VAR)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_user_repos(username: str) -> list[dict]:
    """Public, non-fork repos for `username`, sorted by most-recently-pushed,
    capped at MAX_REPOS_TO_PROCESS. Forks are excluded by default -- GitHub's
    repos-list response includes them, and without filtering, a user would
    get credited with whatever language/README content exists in a project
    they merely forked or cloned, not authored.

    Fails soft: returns [] on any network/HTTP error, invalid username, or
    rate-limit exhaustion -- same convention as job_scraper.scrape_jobs(),
    so a GitHub-fetch failure degrades the pipeline rather than crashing it.
    """
    try:
        response = requests.get(
            f"{GITHUB_API_BASE}/users/{username}/repos",
            headers=_headers(),
            params={
                "type": "owner",
                "sort": "pushed",
                "direction": "desc",
                "per_page": MAX_REPOS_TO_PROCESS,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        repos = response.json()
        return [r for r in repos if not r.get("fork", False)]
    except requests.RequestException as exc:
        # Silent-but-for-this-log-line is deliberate: a bad username, an
        # expired/missing GITHUB_TOKEN, or an exhausted rate limit should
        # never crash the pipeline (see the fails-soft docstring above), but
        # it also shouldn't be indistinguishable from "this user genuinely
        # has no GitHub skills to contribute" -- that would make a real
        # outage or misconfigured token invisible during testing/a demo.
        logger.warning("github_client: fetch_user_repos(username=%r) failed: %s", username, exc)
        return []


def fetch_repo_readme(owner: str, repo: str) -> str:
    """Raw README text for owner/repo, or "" if the repo has none or the
    request fails (rate limit, network error, private repo, etc.) -- fails
    soft, same convention as fetch_user_repos()."""
    try:
        response = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/readme",
            headers={**_headers(), "Accept": "application/vnd.github.raw+json"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        # A 404 here just means this particular repo has no README -- a
        # normal, frequent, expected case (small/example repos routinely
        # skip one), not worth warning-level noise. Anything else (network
        # error, rate limit, auth failure) is a real problem worth the same
        # visibility as fetch_user_repos()'s failure log above.
        if isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404:
            return ""
        logger.warning("github_client: fetch_repo_readme(owner=%r, repo=%r) failed: %s", owner, repo, exc)
        return ""


# Confirmed empirically (not assumed) against a real README (psf/requests) --
# see NOTES.md's Step 4 section for the full before/after. Two findings, one
# expected and one that corrected an initial hypothesis:
#   - The tokenizer handles ordinary markdown punctuation (headers, links,
#     badges, bold/italic) fine on its own -- no stripping needed for those,
#     same as it already tolerates messy PDF-extracted resume text.
#   - Code (both fenced ```...``` blocks AND inline `...` spans) is a real
#     noise source: short variable names in example code (e.g. `r = ...`,
#     `-c` as a git flag) collide with real skill abbreviations (R, C), and
#     numeric stats in inline code (`300M downloads`) collide with obscure
#     language names (M). Both fenced and inline code needed stripping --
#     fenced-only left the inline-code false positives (`c`, `m (programming
#     language)`) in place. The inline-code pattern must NOT exclude
#     newlines: a real inline span can be word-wrapped across a line break
#     in the raw source, and an over-eager `\n`-excluding pattern silently
#     fails to close that span, leaking its content back into extraction.
_FENCED_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]+`")


def clean_markdown_for_extraction(text: str) -> str:
    text = _FENCED_CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(" ", text)
    return text


def fetch_github_skill_text(username: str) -> dict[str, str]:
    """Three text blobs for `username`'s non-fork repos, one per signal, so
    the caller can run extract_skills_with_skillner() on each independently:
      - repo_names: space-joined repo names, as-is (exact-tier matching
        already handles hyphen/underscore-bounded substrings correctly, e.g.
        "react" inside "react-dashboard", since "-"/"_" aren't \\w characters
        -- no extra splitting needed).
      - languages: space-joined primary `language` field per repo (GitHub
        Linguist names, e.g. "Python", "TypeScript", "Dockerfile"). Uses
        only the free field already in the repos-list response, not the
        separate per-repo /languages breakdown endpoint -- that would double
        the API cost (one extra call per repo) for a full byte-weighted
        breakdown instead of just the dominant language, which isn't needed
        here.
      - readmes: cleaned (see clean_markdown_for_extraction()) README text,
        concatenated across repos.

    Returns empty strings for all three if the user has no repos or the
    fetch fails -- fetch_user_repos() already fails soft.
    """
    repos = fetch_user_repos(username)

    repo_names = " ".join(r["name"] for r in repos)
    languages = " ".join(r["language"] for r in repos if r.get("language"))

    readme_texts = []
    for r in repos:
        readme = fetch_repo_readme(username, r["name"])
        if readme:
            readme_texts.append(clean_markdown_for_extraction(readme))
    readmes = "\n\n".join(readme_texts)

    return {
        "repo_names": repo_names,
        "languages": languages,
        "readmes": readmes,
    }
