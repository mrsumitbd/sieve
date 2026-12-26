"""
tests/test_repo_age.py

The creation date and age of a repository, from the GitHub search result to
the manifest, together with the linter and formatter report. GitHub is mocked
and the clone is a local directory, so nothing touches the network.
"""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sieve.config import SIEVEConfig
from sieve.core.discovery import _to_metadata, repo_age_days
from sieve.pipeline import run_pipeline

UTC = timezone.utc


@pytest.mark.parametrize("created,now,days", [
    (datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC), 366),
    (datetime(2024, 1, 1, 12, tzinfo=UTC), datetime(2024, 1, 2, 11, tzinfo=UTC), 0),
    (datetime(2024, 1, 1, 12, tzinfo=UTC), datetime(2024, 1, 2, 12, tzinfo=UTC), 1),
    # A local clock slightly behind GitHub's must not give a negative age
    (datetime(2024, 1, 1, 12, tzinfo=UTC), datetime(2024, 1, 1, 11, tzinfo=UTC), 0),
])
def test_age_is_whole_days(created, now, days):
    assert repo_age_days(created, now) == days


def _search_result(created_at):
    commit = SimpleNamespace(commit=SimpleNamespace(committer=SimpleNamespace(date=datetime(2024, 5, 1, tzinfo=UTC))))
    return SimpleNamespace(
        full_name="o/r", html_url="https://github.com/o/r", stargazers_count=10, default_branch="main",
        created_at=created_at, pushed_at=None, license=None, topics=[], get_commits=lambda: [commit],
    )


def _discovered(created_at):
    with patch("sieve.core.discovery.count_contributors", return_value=3):
        return _to_metadata(_search_result(created_at), "Python", 1, None)


@pytest.mark.parametrize("tz", [UTC, None])
def test_discovery_records_the_creation_date_and_the_age(tz):
    # tz None: a client that returns times without a zone, which are UTC
    created = datetime.now(UTC).replace(microsecond=0) - timedelta(days=400, hours=1)
    meta = _discovered(created.replace(tzinfo=tz))
    assert datetime.fromisoformat(meta.created_at) == created
    assert meta.age_days == 400


def test_a_missing_creation_date_is_reported_as_unknown():
    meta = _discovered(None)
    assert (meta.created_at, meta.age_days) == (None, None)


def _run(tmp_path, files):
    meta = _discovered(datetime(2024, 1, 1, tzinfo=UTC))

    def clone(_name, target):
        for name, content in files.items():
            path = Path(target) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        return True

    config = SIEVEConfig(language="Python", start_date=date(2024, 1, 1), end_date=date(2025, 1, 1),
                         output_dir=str(tmp_path / "out"))
    with patch("sieve.pipeline.discover_repos", return_value=iter([meta])), \
         patch("sieve.pipeline._fetch_quota", return_value=None), \
         patch("sieve.pipeline._clone_repo", side_effect=clone):
        summary = run_pipeline(config)
    (entry,) = json.loads((tmp_path / "out" / "manifest.json").read_text())["repos"]
    return meta, summary, entry


def test_the_manifest_and_the_summary_carry_both(tmp_path):
    meta, summary, entry = _run(tmp_path, {
        "a.py": "def f():\n    return 1\n", ".flake8": "[flake8]\n",
        "tests/pyproject.toml": "[tool.black]\n",
    })
    assert entry["created_at"] == "2024-01-01T00:00:00+00:00"
    assert entry["age_days"] == meta.age_days > 365
    assert entry["style_tools"] == {
        "linter_present": True, "formatter_present": False,
        "linters": ["flake8"], "formatters": [], "config_files": [".flake8"],
    }
    (stats,) = summary["repo_stats"]
    assert (stats["age_days"], stats["linter_present"], stats["formatter_present"]) == (meta.age_days, True, False)
