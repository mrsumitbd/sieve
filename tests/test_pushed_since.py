"""
tests/test_pushed_since.py

The push-date filter: older repositories that are still active. It is checked
from each interface down to the queries sent, using the fake GitHub client of
test_discovery_completeness.py extended to apply the pushed: qualifier.
"""

import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from sieve.cli import app
from sieve.config import SIEVEConfig
from sieve.core.discovery import DiscoveryReport, _to_metadata, build_query
from sieve.pipeline import run_pipeline
from test_discovery_completeness import END, START, FakeGithub, _manifest, _run, make_repos, run_discovery

SINCE = date(2026, 1, 1)
HOME = str(Path(__file__).resolve().parents[1] / "src" / "sieve" / "ui" / "Home.py")
_PUSHED = re.compile(r"pushed:>=(\d{4}-\d{2}-\d{2})")


class PushAwareGithub(FakeGithub):
    def _matching(self, query):
        hits = super()._matching(query)
        since = _PUSHED.search(query)
        if since:
            hits = [r for r in hits if r.pushed_at.date() >= date.fromisoformat(since.group(1))]
        return hits


def pushed_repos(n):
    """n repos whose last pushes cycle over the day before, the day of and the day after SINCE."""
    repos = make_repos(n)
    for i, repo in enumerate(repos):
        repo.pushed_at = datetime(2025, 12, 31, 12, tzinfo=timezone.utc) + timedelta(days=i % 3)
    return repos


class TestQuery:
    def test_the_filter_is_an_inclusive_lower_bound_next_to_the_creation_range(self):
        assert build_query("Python", date(2008, 1, 1), date(2019, 12, 31), 10, SINCE) == (
            "language:python created:2008-01-01..2019-12-31 pushed:>=2026-01-01 "
            "stars:>=10 fork:false archived:false"
        )

    def test_without_it_the_query_is_unchanged(self):
        assert build_query("Python", START, END, 10) == (
            "language:python created:2024-01-01..2024-12-31 stars:>=10 fork:false archived:false"
        )


class TestDiscovery:
    @pytest.mark.parametrize("cap", [1000, 1500, None], ids=["single-query", "ranked-windows", "all-windows"])
    def test_every_query_carries_it_and_only_active_repos_are_found(self, cap):
        repos = pushed_repos(4_500)
        active = {r.full_name for r in repos if r.pushed_at.date() >= SINCE}
        fake = PushAwareGithub(repos)
        report = DiscoveryReport()

        found = {m.full_name for m in run_discovery(fake, max_repos=cap, pushed_since=SINCE, report=report)}

        assert found <= active
        assert len(found) == min(cap or len(active), len(active))
        sent = fake.search_queries + fake.count_queries
        assert all("pushed:>=2026-01-01 " in q for q in sent)
        assert sorted(q["query"] for q in report.queries) == sorted(sent)


class TestConfig:
    def test_default_is_no_filter(self):
        assert SIEVEConfig(language="Python", start_date=START, end_date=END).pushed_since is None

    def test_a_malformed_date_is_rejected(self):
        with pytest.raises(ValidationError):
            SIEVEConfig(language="Python", start_date=START, end_date=END, pushed_since="last year")


class TestManifest:
    def test_the_filter_is_in_the_config_and_the_queries(self, tmp_path):
        _run(tmp_path, PushAwareGithub(pushed_repos(30)), pushed_since=SINCE)
        manifest = _manifest(tmp_path)
        assert manifest["config"]["pushed_since"] == "2026-01-01"
        queries = manifest["discovery"]["queries"]
        assert queries and all("pushed:>=2026-01-01 " in q["query"] for q in queries)

    @pytest.mark.parametrize("pushed_at,expected", [
        (datetime(2026, 3, 4, 5, 6, 7, tzinfo=timezone.utc), "2026-03-04T05:06:07+00:00"),
        (datetime(2026, 3, 4, 5, 6, 7), "2026-03-04T05:06:07+00:00"),     # no zone: UTC
        (None, None),
    ])
    def test_each_repository_records_its_last_push(self, tmp_path, pushed_at, expected):
        repo = SimpleNamespace(
            full_name="o/r", html_url="https://github.com/o/r", stargazers_count=10, default_branch="main",
            created_at=None, pushed_at=pushed_at, license=None, topics=[], get_commits=lambda: [],
        )
        with patch("sieve.core.discovery.count_contributors", return_value=3):
            meta = _to_metadata(repo, "Python", 1, None)
        assert meta.pushed_at == expected

        config = SIEVEConfig(language="Python", start_date=START, end_date=END, output_dir=str(tmp_path / "out"))
        with patch("sieve.pipeline.discover_repos", return_value=iter([meta])), \
             patch("sieve.pipeline._fetch_quota", return_value=None), \
             patch("sieve.pipeline._clone_repo", return_value=True):
            run_pipeline(config)
        (entry,) = json.loads((tmp_path / "out" / "manifest.json").read_text())["repos"]
        assert entry["pushed_at"] == expected


_SUMMARY = {
    "total_repos_discovered": 0, "total_repos_processed": 0, "total_repos_failed": 0,
    "total_functions": 0, "total_classes": 0, "failed_repos": [], "output_paths": {},
}


class TestCli:
    ARGS = ["run", "--language", "Python", "--start-date", "2008-01-01", "--end-date", "2019-12-31"]

    def _config(self, *args):
        with patch("sieve.cli.run_pipeline", return_value=_SUMMARY) as pipeline:
            result = CliRunner().invoke(app, list(args))
        assert result.exit_code == 0, result.output
        return pipeline.call_args[0][0]

    def test_flag(self):
        assert self._config(*self.ARGS, "--pushed-since", "2026-01-01").pushed_since == SINCE

    def test_default(self):
        assert self._config(*self.ARGS).pushed_since is None

    def test_config_file(self, tmp_path):
        path = tmp_path / "c.json"
        path.write_text(json.dumps({"language": "Python", "start_date": "2008-01-01",
                                    "end_date": "2019-12-31", "pushed_since": "2026-01-01"}))
        assert self._config("run", "--config", str(path)).pushed_since == SINCE

    def test_a_malformed_date_stops_before_the_run(self):
        with patch("sieve.cli.run_pipeline") as pipeline:
            result = CliRunner().invoke(app, [*self.ARGS, "--pushed-since", "yesterday"])
        assert result.exit_code == 1
        pipeline.assert_not_called()


class TestWebUi:
    @staticmethod
    def _run_with(values):
        at = AppTest.from_file(HOME, default_timeout=30).run()
        for label, value in values.items():
            next(w for w in at.sidebar.date_input if w.label == label).set_value(value)
        at.run()
        assert not at.exception
        preview = json.loads(at.json[0].value)
        with patch("sieve.pipeline.run_pipeline", return_value={**_SUMMARY, "repo_stats": [], "repo_metadata": []}) as p:
            at.sidebar.button[0].click().run()
        assert not at.exception
        return p.call_args[0][0], preview

    def test_empty_by_default(self):
        config, preview = self._run_with({})
        assert config.pushed_since is None
        assert preview["pushed_since"] is None

    def test_old_but_active_repositories_can_be_selected(self):
        config, preview = self._run_with({
            "Repo Creation Lower Bound": date(2008, 1, 1),
            "Repo Creation Upper Bound": date(2010, 12, 31),
            "Last Push On or After (optional)": SINCE,
        })
        assert (config.start_date, config.end_date, config.pushed_since) == (
            date(2008, 1, 1), date(2010, 12, 31), SINCE)
        assert preview["pushed_since"] == "2026-01-01"

    def test_every_picker_reaches_back_to_the_first_github_repositories(self):
        at = AppTest.from_file(HOME, default_timeout=30).run()
        assert len(at.sidebar.date_input) == 3
        assert all(w.min <= date(2007, 10, 1) for w in at.sidebar.date_input)
