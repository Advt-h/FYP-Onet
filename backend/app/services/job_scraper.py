import threading
import time

from bs4 import BeautifulSoup
import requests

# Job listings are cached per role in memory. Every "Generate" used to hit
# LinkedIn again: up to REQUEST_TIMEOUT seconds of waiting per run, and from a
# cloud host (the deployed Space) repeated requests are what get blocked.
# Listings for a role don't change meaningfully within hours, so reuse them.
#
# An empty result (blocked, timed out, or genuinely no listings) is cached for
# much less time, so one bad moment doesn't hide jobs for the rest of the day
# but a demo isn't stuck waiting on a blocked request every run either.
CACHE_TTL_SECONDS = 6 * 60 * 60
EMPTY_RESULT_TTL_SECONDS = 10 * 60
REQUEST_TIMEOUT = 5

_cache: dict[str, tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()
_clock = time.monotonic


def _cache_key(role: str) -> str:
    return role.strip().lower()


def clear_job_cache() -> None:
    with _cache_lock:
        _cache.clear()


def scrape_jobs(role: str) -> list[dict]:
    """Up to 5 LinkedIn job listings for `role`, cached per role.

    Returns copies, so a caller modifying the listings can't change what the
    next caller gets from the cache.
    """
    key = _cache_key(role)
    now = _clock()

    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None:
            stored_at, jobs = cached
            ttl = CACHE_TTL_SECONDS if jobs else EMPTY_RESULT_TTL_SECONDS
            if now - stored_at < ttl:
                return [dict(job) for job in jobs]

    # Fetched outside the lock: two simultaneous misses may both fetch, which
    # is harmless, whereas holding the lock would make every other role wait
    # on a slow LinkedIn response.
    jobs = _fetch_jobs(role)

    with _cache_lock:
        _cache[key] = (_clock(), jobs)
    return [dict(job) for job in jobs]


def _fetch_jobs(role: str) -> list[dict]:
    """
    Scrapes LinkedIn job listings for a given role.

    Args:
        role: Job role name (e.g., "Backend Developer")

    Returns:
        List of job dictionaries with keys: title, company, location, link
    """
    try:
        # Convert role to URL-friendly format
        search_term = role.lower().replace(" ", "+")

        # Make request to LinkedIn
        url = f"https://www.linkedin.com/jobs/search?keywords={search_term}&location=India"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9"
        }

        response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()

        # Parse HTML
        soup = BeautifulSoup(response.content, "html.parser")

        # Find job cards
        job_cards = soup.find_all("div", class_="base-card")

        jobs = []
        for card in job_cards[:5]:  # Max 5 jobs
            # Extract title
            title_elem = card.find(class_="base-search-card__title")
            if not title_elem:
                continue
            title = title_elem.get_text(strip=True)

            # Extract company
            company_elem = card.find(class_="base-search-card__subtitle")
            company = company_elem.get_text(strip=True) if company_elem else ""

            # Extract location
            location_elem = card.find(class_="job-search-card__location")
            location = location_elem.get_text(strip=True) if location_elem else ""

            # Extract link
            link_elem = card.find("a", class_="base-card__full-link")
            link = link_elem.get("href", "") if link_elem else ""

            jobs.append({
                "title": title,
                "company": company,
                "location": location,
                "link": link
            })

        return jobs

    except Exception:
        return []
