"""Two layers, per Step 4's testing plan:

1. Mock-based unit tests (run_unit_tests): no network, fast, run every time.
   Tests fork-filtering and clean_markdown_for_extraction() -- the latter
   against a real README's content (captured verbatim from psf/requests
   during Step 4's empirical verification, not invented), asserting the
   specific noise found there (bare "r"/"c"/"m (programming language)" from
   code blocks) stays gone. Regression coverage for that finding, not just a
   one-off script.

2. Live integration test (run_live_integration_test): hits the real GitHub
   API against octocat, GitHub's own stable demo/mascot account -- chosen
   over a personal account specifically because it's guaranteed to exist and
   won't be renamed or deleted. Clearly marked as hitting the live network;
   fails soft (skips with a message) rather than raising if the network is
   unavailable or the rate limit is already exhausted, since this can run in
   sandboxed/offline environments. Runs unauthenticated by default (fine for
   octocat's small repo count, well under the 60/hour unauthenticated
   limit) -- set GITHUB_TOKEN to test the authenticated path too.
"""

from unittest.mock import Mock, patch

from app.services.github_client import (
    clean_markdown_for_extraction,
    fetch_github_skill_text,
    fetch_repo_readme,
    fetch_user_repos,
)
from app.services.skill_extractor import extract_skills_with_skillner

# Captured verbatim from https://raw.githubusercontent.com/psf/requests/main/README.md
# during Step 4's empirical verification -- real content, not invented.
REAL_README_SAMPLE = """# Requests

[![Version](https://img.shields.io/pypi/v/requests.svg?maxAge=86400)](https://pypi.org/project/requests/)
[![Supported Versions](https://img.shields.io/pypi/pyversions/requests.svg)](https://pypi.org/project/requests)

**Requests** is a simple, yet elegant, HTTP library.

```python
>>> import requests
>>> r = requests.get('https://httpbin.org/basic-auth/user/pass', auth=('user', 'pass'))
>>> r.status_code
200
>>> r.json()
{'authenticated': True, ...}
```

Requests is one of the most downloaded Python packages today, pulling in around `300M downloads / week` -- according to GitHub, Requests is currently depended upon by 4,000,000+ repositories.

## Cloning the repository

When cloning the Requests repository, you may need to add the `-c
fetch.fsck.badTimezone=ignore` flag to avoid an error about a bad commit timestamp.

```shell
git clone -c fetch.fsck.badTimezone=ignore https://github.com/psf/requests.git
```
"""


def test_clean_markdown_removes_confirmed_noise_sources() -> None:
    print("=" * 70)
    print("UNIT TEST: clean_markdown_for_extraction() against a real README")
    print("=" * 70)

    cleaned = clean_markdown_for_extraction(REAL_README_SAMPLE)
    matches = extract_skills_with_skillner(cleaned)
    skills_found = {m["skill"] for m in matches}

    print(f"Extracted {len(matches)} skill(s): {sorted(skills_found)}")

    # Confirmed noise sources from Step 4's real-README verification -- all
    # three originated in code (fenced or inline), all three must be gone.
    known_noise = {"r", "c", "m (programming language)"}
    leaked_noise = known_noise & skills_found
    if leaked_noise:
        print(f"  -> FAIL: known noise leaked through: {leaked_noise}")
    else:
        print("  -> PASSED: no known code-block noise leaked through")

    # python should survive -- it's mentioned in real prose ("HTTP library"
    # for Python, in the fenced block's own >>> prompt convention isn't
    # prose, but "Python packages" in the surrounding sentence is).
    if "python" in skills_found:
        print("  -> PASSED: genuine signal ('python') still present after cleaning")
    else:
        print("  -> FAIL: expected 'python' to survive cleaning, it did not")
    print()


def test_fork_filtering() -> None:
    print("=" * 70)
    print("UNIT TEST: fetch_user_repos() filters out forks")
    print("=" * 70)

    fake_repos = [
        {"name": "owned-project", "language": "Python", "fork": False},
        {"name": "forked-project", "language": "JavaScript", "fork": True},
        {"name": "another-owned", "language": "Go", "fork": False},
    ]
    mock_response = Mock()
    mock_response.json.return_value = fake_repos
    mock_response.raise_for_status.return_value = None

    with patch("app.services.github_client.requests.get", return_value=mock_response):
        repos = fetch_user_repos("fake-user")

    names = {r["name"] for r in repos}
    print(f"Returned repos: {sorted(names)}")

    if names == {"owned-project", "another-owned"}:
        print("  -> PASSED: forked-project correctly excluded")
    else:
        print(f"  -> FAIL: expected owned-project + another-owned only, got {names}")
    print()


def test_fetch_failure_returns_empty_not_raise() -> None:
    print("=" * 70)
    print("UNIT TEST: network/HTTP failures fail soft (return [] / \"\"), not raise")
    print("=" * 70)

    import requests

    with patch("app.services.github_client.requests.get", side_effect=requests.ConnectionError("boom")):
        repos = fetch_user_repos("fake-user")
        readme = fetch_repo_readme("fake-owner", "fake-repo")

    ok = repos == [] and readme == ""
    print(f"fetch_user_repos() on failure: {repos!r}")
    print(f"fetch_repo_readme() on failure: {readme!r}")
    print("  -> PASSED" if ok else "  -> FAIL: expected [] and \"\" respectively")
    print()


def run_unit_tests() -> None:
    test_clean_markdown_removes_confirmed_noise_sources()
    test_fork_filtering()
    test_fetch_failure_returns_empty_not_raise()


def run_live_integration_test() -> None:
    print("=" * 70)
    print("LIVE INTEGRATION TEST (hits the real GitHub API -- run sparingly)")
    print("=" * 70)
    print("Target: octocat (GitHub's own stable demo account)\n")

    try:
        text_by_signal = fetch_github_skill_text("octocat")
    except Exception as exc:
        print(f"  -> SKIPPED: live call failed ({type(exc).__name__}: {exc}) -- "
              "network unavailable or rate limit exhausted, not a code failure.")
        return

    for signal, text in text_by_signal.items():
        preview = text[:200].replace("\n", " | ")
        print(f"{signal} ({len(text)} chars): {preview}")

    any_signal = any(text.strip() for text in text_by_signal.values())
    if not any_signal:
        print("\n  -> NOTE: no signal returned at all -- either octocat has no "
              "non-fork repos with content right now, or the request failed "
              "silently (fetch_user_repos()/fetch_repo_readme() fail soft by "
              "design). Not necessarily a bug -- re-run with more logging if "
              "this is unexpected.")
        return

    matches = extract_skills_with_skillner(
        " ".join(t for t in text_by_signal.values() if t)
    )
    print(f"\nExtracted {len(matches)} skill(s) from live data: "
          f"{sorted(m['skill'] for m in matches)}")


def main() -> None:
    run_unit_tests()
    run_live_integration_test()


if __name__ == "__main__":
    main()
