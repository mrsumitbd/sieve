"""
tests/test_search_queries.py

manifest.json records every repository search SIEVE sends to GitHub, so that
others can see and repeat how the repositories were found. The recorded list
is compared with what the fake GitHub client of test_discovery_completeness.py
actually received.
"""

from datetime import date, datetime, timezone

import pytest
from github import GithubException

from sieve.core.discovery import DiscoveryReport, build_query
from sieve.core.github_limits import GitHubQuotaError
from test_discovery_completeness import (
    END,
    START,
    TOKEN,
    FakeGithub,
    FakeRepo,
    _manifest,
    _run,
    make_repos,
    rate_limit_error,
    run_discovery,
)

FIELDS = {"query", "purpose", "sort", "order", "total_count", "sent_at"}


def of(queries, purpose):
    return [q for q in queries if q["purpose"] == purpose]


def strings(queries, purpose):
    return [q["query"] for q in of(queries, purpose)]


def discover(fake, **kwargs):
    report = DiscoveryReport()
    run_discovery(fake, report=report, **kwargs)
    return report


class TestSingleQuery:
    def test_the_query_is_recorded_as_sent(self):
        fake = FakeGithub(make_repos(3_000))
        report = discover(fake, max_repos=20)

        assert len(report.queries) == 1
        entry = report.queries[0]
        assert set(entry) == FIELDS
        assert entry["query"] == fake.search_queries[0] == build_query("Python", START, END, 10)
        assert (entry["purpose"], entry["sort"], entry["order"]) == ("search", "stars", "desc")

    def test_total_is_null_because_github_is_not_asked_for_it(self):
        report = discover(FakeGithub(make_repos(3_000)), max_repos=20)
        assert report.queries[0]["total_count"] is None

    def test_cap_of_zero_sends_and_records_nothing(self):
        assert discover(FakeGithub(make_repos(5)), max_repos=0).queries == []


class TestWindows:
    @pytest.mark.parametrize("cap", [None, 1500], ids=["no-cap", "cap-above-1000"])
    def test_every_query_of_a_split_search_is_recorded_in_order(self, cap):
        fake = FakeGithub(make_repos(5_000))
        report = discover(fake, max_repos=cap)

        assert len(fake.search_queries) > 1
        assert strings(report.queries, "search") == fake.search_queries
        assert strings(report.queries, "count") == fake.count_queries
        assert len(report.queries) == len(fake.search_queries) + len(fake.count_queries)
        assert len(of(report.queries, "search")) == report.slices

    def test_totals_are_those_github_reported(self):
        fake = FakeGithub(make_repos(5_000))
        report = discover(fake)
        for entry in report.queries:
            assert entry["total_count"] == len(fake._matching(entry["query"]))
        assert report.queries[0]["total_count"] == report.total_matching == 5_000

    def test_count_requests_are_not_sorted(self):
        report = discover(FakeGithub(make_repos(50)))
        assert [(q["purpose"], q["sort"], q["order"]) for q in report.queries] == [
            ("count", None, None), ("search", "stars", "desc"),
        ]

    def test_a_search_that_matches_nothing_is_still_recorded(self):
        report = discover(FakeGithub([]))
        assert [(q["purpose"], q["total_count"]) for q in report.queries] == [("count", 0)]

    def test_a_day_over_the_limit_keeps_its_true_total(self):
        day = date(2024, 6, 15)
        fake = FakeGithub([FakeRepo(f"busy/r{i}", 50 + i, day, None) for i in range(1_200)])
        report = discover(fake, start=day, end=day)
        assert [q["total_count"] for q in of(report.queries, "search")] == [1_200]


class TestTimesAndErrors:
    def test_sent_at_is_utc_and_in_order(self):
        before = datetime.now(timezone.utc)
        report = discover(FakeGithub(make_repos(2_500)))
        after = datetime.now(timezone.utc)
        times = [datetime.fromisoformat(q["sent_at"]) for q in report.queries]
        assert times == sorted(times)
        assert before <= times[0] and times[-1] <= after

    def test_a_count_that_failed_is_listed_without_a_total(self):
        fake = FakeGithub(make_repos(5_000), count_error=GithubException(500, "boom"), count_error_at=2)
        report = DiscoveryReport()
        with pytest.raises(GithubException):
            run_discovery(fake, report=report)
        assert strings(report.queries, "count") == fake.count_queries
        assert [q["total_count"] for q in report.queries] == [5_000, None]

    def test_queries_sent_before_a_rate_limit_are_kept(self):
        fake = FakeGithub(make_repos(5_000), search_error=rate_limit_error(), search_error_at=2)
        report = DiscoveryReport()
        with pytest.raises(GitHubQuotaError):
            run_discovery(fake, report=report)
        assert strings(report.queries, "search") == fake.search_queries
        assert len(fake.search_queries) == 2

    def test_reports_do_not_share_their_list(self):
        assert DiscoveryReport().queries is not DiscoveryReport().queries


class TestManifest:
    def test_manifest_lists_the_queries_and_no_token(self, tmp_path):
        fake = FakeGithub(make_repos(2_500))
        _run(tmp_path, fake)

        queries = _manifest(tmp_path)["discovery"]["queries"]
        assert strings(queries, "search") == fake.search_queries
        assert strings(queries, "count") == fake.count_queries
        assert all(set(q) == FIELDS for q in queries)
        assert TOKEN not in str(queries)

    def test_partial_run_lists_the_queries_it_sent(self, tmp_path):
        fake = FakeGithub(make_repos(5_000), search_error=rate_limit_error(), search_error_at=3)
        _run(tmp_path, fake)
        discovery = _manifest(tmp_path)["discovery"]
        assert discovery["complete"] is False
        assert strings(discovery["queries"], "search") == fake.search_queries
