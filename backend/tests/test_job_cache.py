"""LinkedIn job listings are cached per role.

Every Generate used to wait on LinkedIn again (up to the request timeout),
and repeated requests from a cloud host are what get blocked.
"""

import pytest

from app.services import job_scraper

CARD = (
    '<div class="base-card"><h3 class="base-search-card__title">{title}</h3>'
    '<h4 class="base-search-card__subtitle">Acme</h4>'
    '<span class="job-search-card__location">Bengaluru</span>'
    '<a class="base-card__full-link" href="https://example.com/{title}"></a></div>'
)


class FakeResponse:
    def __init__(self, html):
        self.content = html.encode()

    def raise_for_status(self):
        pass


@pytest.fixture()
def linkedin(monkeypatch):
    """Fake LinkedIn: counts requests; set `.html` to control the reply or
    `.fail = True` to make the request raise. Also a controllable clock."""

    class Fake:
        calls = 0
        html = CARD.format(title="Backend Engineer")
        fail = False
        now = 1000.0

    def fake_get(url, headers, timeout):
        Fake.calls += 1
        assert timeout == job_scraper.REQUEST_TIMEOUT
        if Fake.fail:
            raise TimeoutError("blocked")
        return FakeResponse(Fake.html)

    monkeypatch.setattr(job_scraper.requests, "get", fake_get)
    monkeypatch.setattr(job_scraper, "_clock", lambda: Fake.now)
    job_scraper.clear_job_cache()
    yield Fake
    job_scraper.clear_job_cache()


def test_repeat_requests_for_a_role_reuse_the_cached_listings(linkedin):
    first = job_scraper.scrape_jobs("Software Developers")
    second = job_scraper.scrape_jobs("software developers ")

    assert first == second == [
        {"title": "Backend Engineer", "company": "Acme", "location": "Bengaluru",
         "link": "https://example.com/Backend Engineer"}
    ]
    assert linkedin.calls == 1


def test_listings_are_refetched_after_the_cache_expires(linkedin):
    job_scraper.scrape_jobs("Software Developers")
    linkedin.now += job_scraper.CACHE_TTL_SECONDS + 1
    job_scraper.scrape_jobs("Software Developers")

    assert linkedin.calls == 2


def test_an_empty_or_failed_fetch_is_retried_much_sooner(linkedin):
    linkedin.fail = True
    assert job_scraper.scrape_jobs("Web Developers") == []
    assert job_scraper.scrape_jobs("Web Developers") == []
    assert linkedin.calls == 1, "a failed fetch should still be cached briefly"

    linkedin.fail = False
    linkedin.now += job_scraper.EMPTY_RESULT_TTL_SECONDS + 1
    assert len(job_scraper.scrape_jobs("Web Developers")) == 1
    assert linkedin.calls == 2


def test_different_roles_are_cached_separately(linkedin):
    job_scraper.scrape_jobs("Software Developers")
    job_scraper.scrape_jobs("Web Developers")

    assert linkedin.calls == 2


def test_callers_get_copies_not_the_cached_objects(linkedin):
    jobs = job_scraper.scrape_jobs("Software Developers")
    jobs[0]["title"] = "changed by a caller"
    jobs.append({"title": "extra"})

    again = job_scraper.scrape_jobs("Software Developers")
    assert again[0]["title"] == "Backend Engineer"
    assert len(again) == 1
