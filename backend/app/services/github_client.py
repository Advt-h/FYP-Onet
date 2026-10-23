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


class GitHubFetchError(Exception):
    """Raised by fetch_user_repos()/fetch_repo_readme() when a GitHub API call
    fails for a *real* reason -- rate limit, missing/expired token, bad
    username (404), timeout, or a network error -- as opposed to a
    legitimately empty result (a user with zero non-fork repos, or a repo
    with no README).

    `kind` is a short machine tag:
      "rate_limit" | "auth" | "not_found" | "timeout" | "network" | "http_error"
    str(exc) is a human-readable one-liner suitable for dropping straight
    into state["stage_errors"].

    Before Step 12 these failures were swallowed (logged at WARNING on this
    module's non-propagating logger, then `[]`/`""` returned), which made a
    rate-limited or misconfigured fetch indistinguishable from "this user
    genuinely has no GitHub skills" -- and let enrich_with_github_skills_tool()
    persist that empty result as a valid 24h cache entry. Raising instead lets
    the caller record the reason and mark the fetch failed so it retries."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


# Accepts what users actually paste into a "GitHub username" field: a bare
# login, "@login", or a full/partial profile URL
# (https://github.com/login, github.com/login/, www.github.com/login?tab=...).
# Everything after the login (repo path, query string, fragment, trailing
# slash) is dropped. Returns None for empty/whitespace-only input so callers
# can treat "no username" uniformly.
_GITHUB_URL_PREFIXES = (
    "https://github.com/",
    "http://github.com/",
    "https://www.github.com/",
    "http://www.github.com/",
    "www.github.com/",
    "github.com/",
)


def normalize_github_username(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None

    lowered = cleaned.lower()
    for prefix in _GITHUB_URL_PREFIXES:
        if lowered.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break

    cleaned = cleaned.strip().lstrip("@").strip("/")
    # Keep only the first path segment (the login) -- drop any /repo, ?query
    # or #fragment a pasted profile/repo URL carried along.
    for separator in ("/", "?", "#", " "):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0]

    cleaned = cleaned.strip()
    return cleaned or None


def github_auth_mode() -> str:
    """"token" if a GITHUB_TOKEN is present in the environment (5,000/hour
    rate limit), "none" otherwise (60/hour, shared per source IP). Read at
    call time, so it reflects the environment after main.py's load_dotenv()."""
    return "token" if os.getenv(GITHUB_TOKEN_ENV_VAR) else "none"


def _headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv(GITHUB_TOKEN_ENV_VAR)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _classify_request_exception(exc: requests.RequestException, *, context: str) -> GitHubFetchError:
    """Maps a requests exception to a typed GitHubFetchError with a specific
    `kind` and a message that names the concrete cause, so the pipeline can
    surface "GitHub fetch failed for 'foo': rate limit exceeded" instead of a
    bare empty result."""
    if isinstance(exc, requests.Timeout):
        return GitHubFetchError(f"{context}: request timed out after {REQUEST_TIMEOUT}s", "timeout")
    if isinstance(exc, requests.ConnectionError):
        return GitHubFetchError(f"{context}: network/connection error ({exc})", "network")
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status_code = exc.response.status_code
        rate_limit_remaining = exc.response.headers.get("X-RateLimit-Remaining")
        if status_code == 401:
            return GitHubFetchError(
                f"{context}: authentication failed (HTTP 401) -- GITHUB_TOKEN is missing, "
                "expired, or invalid",
                "auth",
            )
        if status_code in (403, 429) and rate_limit_remaining == "0":
            return GitHubFetchError(
                f"{context}: GitHub API rate limit exceeded (HTTP {status_code}) -- set "
                "GITHUB_TOKEN to raise the limit from 60/hour to 5,000/hour",
                "rate_limit",
            )
        if status_code == 403:
            return GitHubFetchError(
                f"{context}: forbidden (HTTP 403) -- likely a rate limit, or a token "
                "without the required scope",
                "rate_limit",
            )
        if status_code == 404:
            return GitHubFetchError(f"{context}: not found (HTTP 404) -- check the username", "not_found")
        return GitHubFetchError(f"{context}: HTTP {status_code}", "http_error")
    return GitHubFetchError(f"{context}: {type(exc).__name__}: {exc}", "network")


def fetch_user_repos(username: str) -> list[dict]:
    """Public, non-fork repos for `username`, sorted by most-recently-pushed,
    capped at MAX_REPOS_TO_PROCESS. Forks are excluded by default -- GitHub's
    repos-list response includes them, and without filtering, a user would
    get credited with whatever language/README content exists in a project
    they merely forked or cloned, not authored.

    Returns [] only for a genuinely empty (non-fork) repo list. Raises
    GitHubFetchError on any network/HTTP failure (bad username -> 404,
    missing/expired GITHUB_TOKEN -> 401, rate-limit exhaustion -> 403/429,
    timeout, connection error) -- the caller decides whether to fail soft or
    record the reason (see enrich_with_github_skills_tool()). This replaces
    the earlier swallow-and-return-[] behavior, which made a real outage
    indistinguishable from "no GitHub skills"."""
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
        error = _classify_request_exception(exc, context=f"fetch_user_repos(username={username!r})")
        logger.warning("github_client: %s", error)
        raise error from exc


def fetch_recent_pushes(username: str, limit: int = 5) -> list[dict]:
    """The cheap freshness probe behind the agent's check_github_freshness
    tool: ONE repos-list request (same endpoint/params as fetch_user_repos(),
    just a smaller page), versus a full fetch's 1 + one README call per repo.
    Returns up to `limit` non-fork repos, most-recently-pushed first, as
    {name, pushed_at (ISO-8601 string), language, description}. Forks are
    dropped after the request, so fewer than `limit` can come back.

    Same error contract as fetch_user_repos(): raises a typed
    GitHubFetchError on any real failure, [] only for a user with no repos."""
    try:
        response = requests.get(
            f"{GITHUB_API_BASE}/users/{username}/repos",
            headers=_headers(),
            params={
                "type": "owner",
                "sort": "pushed",
                "direction": "desc",
                "per_page": limit,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return [
            {
                "name": repo["name"],
                "pushed_at": repo.get("pushed_at"),
                "language": repo.get("language"),
                "description": repo.get("description"),
            }
            for repo in response.json()
            if not repo.get("fork", False)
        ]
    except requests.RequestException as exc:
        error = _classify_request_exception(exc, context=f"fetch_recent_pushes(username={username!r})")
        logger.warning("github_client: %s", error)
        raise error from exc


def fetch_repo_readme(owner: str, repo: str) -> str:
    """Raw README text for owner/repo, or "" if the repo simply has none
    (HTTP 404 -- a normal, frequent case: small/example repos routinely skip
    one). Raises GitHubFetchError for any other failure (rate limit, auth,
    network, timeout) -- same "real failure is visible, not swallowed"
    contract as fetch_user_repos()."""
    try:
        response = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}/readme",
            headers={**_headers(), "Accept": "application/vnd.github.raw+json"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        if (
            isinstance(exc, requests.HTTPError)
            and exc.response is not None
            and exc.response.status_code == 404
        ):
            return ""
        error = _classify_request_exception(
            exc, context=f"fetch_repo_readme(owner={owner!r}, repo={repo!r})"
        )
        logger.warning("github_client: %s", error)
        raise error from exc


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

    Returns empty strings for all three if the user has no non-fork repos.
    Propagates GitHubFetchError (from fetch_user_repos()/fetch_repo_readme())
    on a real fetch failure -- callers must decide how to handle it rather
    than seeing a silent empty result.
    """
    logger.info(
        "github_client: fetching skill text for username=%r (auth=%s)",
        username,
        github_auth_mode(),
    )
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
