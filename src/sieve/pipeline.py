"""
sieve/pipeline.py

Main orchestrator. Ties together:
  discovery → (optional: quality scoring) → acquisition
  → extraction → deduplication → export

Discovery is a generator, but the pipeline reads it to the end into a list
before any repository is cloned, so the full candidate list is known first.

When engineered_only=True, that list is then filtered in two phases:
  Phase 1: collect quality metrics for all candidate repos
  Phase 2: compute population-level Q1 thresholds and keep the passing repos

When engineered_only=False, the list goes straight to extraction.

Either way, repositories are cloned one at a time during extraction, after
discovery has finished.
"""

import logging
import math
import os
import random
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Optional, Union

from github.GithubException import BadCredentialsException, RateLimitExceededException
from pydantic import SecretStr

from sieve.config import SIEVEConfig
from sieve.core.discovery import discover_repos, make_client, DiscoveryReport, RepoMetadata
from sieve.core.github_limits import (
    MAX_WAITS_PER_CALL,
    MIN_CALLS_REQUIRED,
    GitHubAuthError,
    GitHubQuotaError,
    QuotaInfo,
    RateLimitWaiter,
    build_exhausted_message,
    format_quota_line,
    format_reset,
    read_quota,
    reset_time_from_exception,
)
from sieve.core.ai_config import detect_ai_tool_config
from sieve.core.detection import detect_test_suite
from sieve.core.extraction import (
    EXTRACTION_SKIP_DIRS, extract_from_repo, count_repo_contents, count_skipped_files,
    count_minified_files,
    FunctionRecord, ClassRecord,
)
from sieve.core.deduplication import deduplicate
from sieve.core.export import count_agent_scored, count_agent_truncated, export_dataset
from sieve.core.style import detect_style_tools
from sieve.core.quality import collect_metrics, apply_filters, RepoQualityMetrics

logger = logging.getLogger(__name__)


def _fetch_quota(github_token: Union[str, SecretStr, None]) -> Optional[QuotaInfo]:
    """
    Read the GitHub quota once. Returns None if it cannot be read.

    Raises GitHubAuthError if GitHub rejects the token.
    """
    try:
        return read_quota(make_client(github_token), authenticated=bool(github_token))
    except BadCredentialsException as e:
        raise GitHubAuthError() from e
    except Exception as e:
        logger.warning(f"Could not read GitHub rate limit: {e}")
        return None


def _clone_repo(repo_full_name: str, target_dir: str) -> bool:
    """Shallow clone a GitHub repo. Returns True on success."""
    url = f"https://github.com/{repo_full_name}.git"
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", url, target_dir],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            logger.warning(f"git clone failed for {repo_full_name}: {result.stderr.strip()}")
            return False
        return True
    except subprocess.TimeoutExpired:
        logger.warning(f"git clone timed out for {repo_full_name} — repo too large, skipping")
        return False
    except Exception as e:
        logger.warning(f"git clone error for {repo_full_name}: {e}")
        return False


def _read_commit_sha(clone_path: str) -> Optional[str]:
    """The commit that was cloned, or None if it cannot be read."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=clone_path
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None


def _read_blob_shas(clone_path: str, commit_sha: str) -> dict[str, str]:
    """
    The Git blob hash of every file in a commit, by path relative to the
    repository root; empty if the commit cannot be listed.

    Read from the commit, not computed from the files on disk: a checkout can
    change a file (.gitattributes, core.autocrlf), and its hash with it.
    """
    try:
        # -z: paths as raw bytes, without the quoting Git applies to unusual names
        result = subprocess.run(
            ["git", "ls-tree", "-r", "-z", commit_sha],
            capture_output=True, cwd=clone_path
        )
        if result.returncode != 0:
            return {}
        shas = {}
        for entry in result.stdout.split(b"\0"):
            if entry:
                info, path = entry.split(b"\t", 1)
                _mode, kind, sha = info.split()
                if kind == b"blob":
                    shas[os.path.normpath(os.fsdecode(path))] = sha.decode("ascii")
        return shas
    except Exception:
        return {}


def _identify_sources(
    records: list[Union[FunctionRecord, ClassRecord]],
    clone_path: str,
    commit_sha: str,
) -> None:
    """Fill commit_sha, commit_swhid and blob_sha on the records of one repository."""
    blob_shas = _read_blob_shas(clone_path, commit_sha)
    root = os.path.realpath(clone_path)
    by_path: dict[str, Optional[str]] = {}
    for record in records:
        path = record.file_path
        if path not in by_path:
            # Git stores a symbolic link as a blob holding the target's path. The
            # record's text comes from the target, so that is the file to look up.
            full = os.path.join(root, path)
            if os.path.islink(full):
                by_path[path] = blob_shas.get(os.path.relpath(os.path.realpath(full), root))
            else:
                by_path[path] = blob_shas.get(path)
        record.commit_sha = commit_sha
        record.commit_swhid = f"swh:1:rev:{commit_sha}"
        record.blob_sha = by_path[path]


def _process_repo(
    repo_meta: RepoMetadata,
    config: SIEVEConfig,
    quality_metrics: Optional[RepoQualityMetrics],
    func_cap: Optional[int] = None,
    class_cap: Optional[int] = None,
) -> tuple[list[FunctionRecord], list[ClassRecord], Optional[dict]]:
    """
    Clone, detect, and extract a single repo.
    Returns (functions, classes, metadata_dict) or ([], [], None) on failure.
    """
    repo_name = repo_meta.full_name

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            clone_path = str(Path(tmpdir) / "repo")

            if not _clone_repo(repo_name, clone_path):
                return [], [], None

            # Test suite detection — used for metadata only
            test_report = detect_test_suite(clone_path, config.language)

            # Linter and formatter configuration, also metadata only
            style_report = detect_style_tools(clone_path, config.language)

            # Configuration files of AI coding tools, also metadata only
            ai_config_report = detect_ai_tool_config(clone_path)

            commit_sha = _read_commit_sha(clone_path)

            # Extraction with per-repo caps
            funcs, classes = extract_from_repo(
                repo_path=clone_path,
                language=config.language,
                repo_name=repo_name,
                granularities=config.granularity,
                include_ast=config.export_ast,
                func_cap=func_cap,
                class_cap=class_cap,
            )

            try:
                files_skipped = count_skipped_files(clone_path, config.language)
            except Exception:
                files_skipped = 0

            try:
                minified_files_skipped = count_minified_files(clone_path, config.language)
            except Exception:
                minified_files_skipped = 0

            if commit_sha:
                _identify_sources(funcs + classes, clone_path, commit_sha)

            # Parse direct dependencies from manifest files
            from sieve.core.dependencies import parse_dependencies
            try:
                dependencies = parse_dependencies(clone_path, config.language)
            except Exception:
                dependencies = []

            # Build metadata dict
            meta_dict = {
                "full_name": repo_meta.full_name,
                "url": repo_meta.url,
                "stars": repo_meta.stars,
                "contributors": repo_meta.contributors,
                "created_at": repo_meta.created_at,
                "age_days": repo_meta.age_days,
                "pushed_at": repo_meta.pushed_at,
                "last_commit_date": repo_meta.last_commit_date,
                "default_branch": repo_meta.default_branch,
                "license_spdx": repo_meta.license_spdx,
                "language": repo_meta.language,
                "collected_at": repo_meta.collected_at,
                "topics": repo_meta.topics,
                "test_suite": test_report.to_dict(),
                "style_tools": style_report.to_dict(),
                "ai_tool_config": ai_config_report.to_dict(),
                "dependencies": dependencies,
                # Source files passed over because they sit in vendored/generated/virtualenv dirs
                "extraction_files_skipped": files_skipped,
                # JavaScript files passed over because they are minified or bundled
                "extraction_minified_files_skipped": minified_files_skipped,
            }

            if quality_metrics:
                meta_dict["quality"] = {
                    "pull_request_count": quality_metrics.pull_request_count,
                    "issue_count": quality_metrics.issue_count,
                    "loc": quality_metrics.loc,
                    "comment_lines": quality_metrics.comment_lines,
                    "code_ratio": quality_metrics.code_ratio,
                    "release_count": quality_metrics.release_count,
                    "passes_engineered_filter": quality_metrics.passes_all,
                }

            return funcs, classes, meta_dict

    except Exception as e:
        logger.warning(f"Unexpected error processing {repo_name}: {e} — skipping")
        return [], [], None


def _stratified_caps(counts: dict[str, int], total_cap: int) -> dict[str, int]:
    """
    Split total_cap across repos in proportion to their available counts,
    using the largest remainder method with integer arithmetic only.

    counts maps repo name to the number of extractable records in that repo.
    Returns a dict with the same keys giving each repo's cap. Raises
    ValueError if total_cap is negative.

    The effective total is min(total_cap, sum(counts.values())). When it is
    at least the number of non-empty repos, every non-empty repo first gets
    1 and the rest is shared in proportion to the records beyond the first,
    with leftover units going to the largest remainders (ties broken by
    larger count, then by repo name ascending). When it is smaller than the
    number of non-empty repos, the "at least 1" guarantee cannot hold: the
    repos with the largest counts (ties by repo name ascending) get 1 each
    and every other repo gets 0.

    Guaranteed invariants:
      - sum(caps) == min(total_cap, sum(counts.values()))
      - 0 <= caps[repo] <= counts[repo]
      - empty repos get 0
      - every non-empty repo gets at least 1 when the effective total is at
        least the number of non-empty repos
      - the result is deterministic and independent of dict insertion order

    Runs in O(n log n) for n repos.
    """
    if total_cap < 0:
        raise ValueError(f"total_cap must be >= 0, got {total_cap}")

    total_available = sum(counts.values())
    if total_available == 0:
        return {r: 0 for r in counts}

    effective_cap = min(total_cap, total_available)
    nonempty = [r for r, c in counts.items() if c > 0]
    n = len(nonempty)
    caps = {r: 0 for r in counts}

    if effective_cap < n:
        by_size = sorted(nonempty, key=lambda r: (-counts[r], r))
        for repo in by_size[:effective_cap]:
            caps[repo] = 1
        return caps

    for repo in nonempty:
        caps[repo] = 1
    extra = effective_cap - n
    if extra == 0:
        return caps

    # extra <= sum of (count - 1), so the divisor below is positive
    spare = {r: counts[r] - 1 for r in nonempty}
    spare_total = sum(spare.values())
    remainders = {}
    for repo in nonempty:
        share, remainders[repo] = divmod(extra * spare[repo], spare_total)
        caps[repo] += share
    leftover = effective_cap - sum(caps.values())
    by_remainder = sorted(nonempty, key=lambda r: (-remainders[r], -counts[r], r))
    for repo in by_remainder[:leftover]:
        caps[repo] += 1
    return caps


def _stratified_sample(records: list, cap: int, key: str = "repo") -> list:
    """
    Sample ``cap`` records from ``records`` with proportional allocation
    across repos.  Remainder slots are awarded to repos with the largest
    fractional parts, ensuring the total is exactly ``cap``.

    Args:
        records: List of FunctionRecord or ClassRecord objects.
        cap:     Maximum number of records to keep.
        key:     Attribute name to group by (default ``"repo"``).

    Returns:
        Sampled list of length ``min(len(records), cap)``.
    """
    if len(records) <= cap:
        return records

    by_repo: dict[str, list] = defaultdict(list)
    for r in records:
        by_repo[getattr(r, key)].append(r)

    total = len(records)
    result: list = []
    remainders: dict[str, float] = {}

    for repo, items in by_repo.items():
        exact = cap * len(items) / total
        base = int(exact)
        remainders[repo] = exact - base
        result.extend(random.sample(items, min(base, len(items))))

    # Fill remainder slots from repos with the highest fractional parts
    shortfall = cap - len(result)
    if shortfall > 0:
        sorted_repos = sorted(remainders, key=lambda r: remainders[r], reverse=True)
        for repo in sorted_repos[:shortfall]:
            pool = [x for x in by_repo[repo] if x not in result]
            if pool:
                result.append(random.choice(pool))

    return result


def run_pipeline(
    config: SIEVEConfig,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
) -> dict:
    """
    Execute the full SIEVE pipeline.

    Args:
        config: SIEVEConfig with all parameters set
        progress_callback: Optional callable(message, current, total)

    Returns:
        dict with output paths and summary statistics
    """
    def _progress(msg: str, current: int = 0, total: int = 0):
        logger.info(msg)
        if progress_callback:
            progress_callback(msg, current, total)

    import time as _time
    _pipeline_start = _time.time()

    all_functions: list[FunctionRecord] = []
    all_classes: list[ClassRecord] = []
    repo_metadata_list: list[dict] = []
    failed_repos: list[str] = []

    # ── Phase 1: Discovery ────────────────────────────────────────────────────

    import time as _time
    _discovery_start = _time.time()
    _progress("Starting repo discovery...")

    authenticated = bool(config.github_token)
    rate_limited = False
    rate_limit_reset = None

    # One waiter for the whole run, so every wait is counted in the same place.
    # Disabled unless the config asks for waiting; then it behaves as a no-op.
    limiter = RateLimitWaiter(enabled=config.wait_for_rate_limit, progress=_progress)

    quota = _fetch_quota(config.github_token)
    # With waiting on, an exhausted quota is waited out (and re-read) instead of ending the run.
    waits = 0
    while (
        limiter.enabled and quota is not None
        and quota.core_remaining < MIN_CALLS_REQUIRED and waits < MAX_WAITS_PER_CALL
    ):
        _progress(format_quota_line(quota))
        limiter.wait_for_reset(quota.core_reset)
        waits += 1
        quota = _fetch_quota(config.github_token)
    if quota is not None:
        _progress(format_quota_line(quota))
        if quota.core_remaining < MIN_CALLS_REQUIRED:
            raise GitHubQuotaError(build_exhausted_message(quota.core_reset, authenticated))

    all_discovered: list[RepoMetadata] = []
    discovery_report = DiscoveryReport()
    _last_progress_time = _time.time()
    try:
        for repo_meta in discover_repos(
            language=config.language,
            start_date=config.start_date,
            end_date=config.end_date,
            min_stars=config.min_stars,
            min_contributors=config.min_contributors,
            max_repos=config.max_repos,
            github_token=config.github_token,
            report=discovery_report,
            limiter=limiter,
            pushed_since=config.pushed_since,
        ):
            all_discovered.append(repo_meta)
            now = _time.time()
            if now - _last_progress_time >= 10:
                _progress(f"  Discovering... {len(all_discovered)} repos found so far")
                _last_progress_time = now
    except BadCredentialsException as e:
        raise GitHubAuthError() from e
    except (RateLimitExceededException, GitHubQuotaError) as e:
        # GitHubQuotaError carries the original exception as its cause (and so the reset time).
        limit = e.__cause__ if isinstance(e, GitHubQuotaError) else e
        rate_limit_reset = reset_time_from_exception(limit) if limit is not None else None
        if not all_discovered:
            if isinstance(e, GitHubQuotaError):
                raise
            raise GitHubQuotaError(build_exhausted_message(rate_limit_reset, authenticated)) from e
        rate_limited = True
        discovery_report.complete = False   # the manifest must not claim a full listing
        _progress(
            f"Warning: GitHub rate limit reached during discovery (resets at "
            f"{format_reset(rate_limit_reset)}). Results are partial: continuing with "
            f"the {len(all_discovered)} repositories found so far."
        )

    problems = []
    if discovery_report.truncated_windows:
        problems.append(
            f"{len(discovery_report.truncated_windows)} single-day window(s) hold more than 1000 "
            "repositories (only the 1000 most-starred of each were collected)"
        )
    if discovery_report.incomplete_results:
        problems.append("GitHub flagged some search results as incomplete")
    if discovery_report.excluded:
        problems.append(
            f"{len(discovery_report.excluded)} repositor{'y' if len(discovery_report.excluded) == 1 else 'ies'} "
            "skipped because their contributors could not be fetched"
        )
    if problems:
        _progress(f"Warning: discovery is incomplete: {'; '.join(problems)}. See \"discovery\" in manifest.json.")

    total_discovered = len(all_discovered)
    _discovery_elapsed = _time.time() - _discovery_start
    _progress(f"Discovered {total_discovered} candidate repositories in {_discovery_elapsed:.1f}s.")

    # ── Phase 2 (conditional): Engineered project filtering ───────────────────

    if config.engineered_only:
        _progress("Engineered project filter enabled — collecting quality metrics...")

        quality_map: dict[str, RepoQualityMetrics] = {}
        for idx, repo_meta in enumerate(all_discovered):
            _progress(
                f"  Quality metrics [{idx+1}/{total_discovered}]: {repo_meta.full_name}",
                idx + 1, total_discovered,
            )
            try:
                metrics = collect_metrics(
                    repo_full_name=repo_meta.full_name,
                    license_spdx=repo_meta.license_spdx,
                    contributor_count=repo_meta.contributors,
                    repo_path=None,   # No clone yet, so LOC will be 0 at this stage
                    github_token=config.github_token,
                    limiter=limiter,
                )
            except BadCredentialsException as e:
                raise GitHubAuthError() from e
            except RateLimitExceededException as e:
                rate_limit_reset = reset_time_from_exception(e)
                if not quality_map:
                    raise GitHubQuotaError(build_exhausted_message(rate_limit_reset, authenticated)) from e
                rate_limited = True
                _progress(
                    f"Warning: GitHub rate limit reached during the engineered filter (resets at "
                    f"{format_reset(rate_limit_reset)}). Results are partial: only the "
                    f"{len(quality_map)} of {total_discovered} repositories checked so far are kept."
                )
                break
            quality_map[repo_meta.full_name] = metrics
            time.sleep(0.3)

        filtered_metrics = apply_filters(list(quality_map.values()))
        passing_names = {m.full_name for m in filtered_metrics if m.passes_all}

        repos_to_process = [r for r in all_discovered if r.full_name in passing_names]
        _progress(
            f"Engineered filter: {total_discovered} → {len(repos_to_process)} repos passed."
        )
    else:
        repos_to_process = all_discovered
        quality_map = {}

    # ── Phase 3: Two-pass extraction ─────────────────────────────────────────
    # Pass 1: Count contents per repo (lightweight, no full extraction)
    # Pass 2: Extract with per-repo caps computed from stratified allocation

    total = len(repos_to_process)
    _progress(f"Beginning extraction on {total} repositories.", 0, total)

    # Pass 1 — Count
    repo_func_counts:  dict[str, int] = {}
    repo_class_counts: dict[str, int] = {}

    if config.max_functions is not None or config.max_classes is not None:
        _progress("Pass 1: Counting extractable records per repository...")
        for idx, repo_meta in enumerate(repos_to_process):
            repo_name = repo_meta.full_name
            with tempfile.TemporaryDirectory() as tmpdir:
                clone_path = str(Path(tmpdir) / "repo")
                if _clone_repo(repo_name, clone_path):
                    fc, cc = count_repo_contents(
                        clone_path, config.language, config.granularity
                    )
                    repo_func_counts[repo_name]  = fc
                    repo_class_counts[repo_name] = cc
            _progress(
                f"  [{idx+1}/{total}] {repo_name}: "
                f"{repo_func_counts.get(repo_name, 0)} funcs, "
                f"{repo_class_counts.get(repo_name, 0)} classes",
                idx + 1, total,
            )

        # Compute stratified per-repo caps
        func_caps  = (_stratified_caps(repo_func_counts,  config.max_functions)
                      if config.max_functions  is not None else {})
        class_caps = (_stratified_caps(repo_class_counts, config.max_classes)
                      if config.max_classes is not None else {})
    else:
        func_caps  = {}
        class_caps = {}

    # Pass 2 — Extract with buffered caps (cap * 2, max cap + 50)
    # Extract more than allocated and cache the surplus for Pass 3,
    # avoiding re-clones entirely in most shortfall cases.
    BUFFER_FACTOR = 2
    BUFFER_MAX    = 50

    def _buffered_cap(cap: int) -> int:
        if cap is None:
            return None
        return min(cap * BUFFER_FACTOR, cap + BUFFER_MAX)

    _progress("Pass 2: Extracting code with per-repository caps...")

    # Surplus cache: repo_name -> (surplus_funcs, surplus_classes)
    surplus_cache: dict[str, tuple[list, list]] = {}

    for idx, repo_meta in enumerate(repos_to_process):
        repo_name = repo_meta.full_name

        qm = quality_map.get(repo_name)

        # Per-repo caps — extract with buffer
        fc = func_caps.get(repo_name)
        cc = class_caps.get(repo_name)

        funcs, classes, meta_dict = _process_repo(
            repo_meta, config, qm,
            func_cap=_buffered_cap(fc),
            class_cap=_buffered_cap(cc),
        )

        if meta_dict is None:
            failed_repos.append(repo_name)
            continue

        # Split into allocated and surplus
        allocated_funcs   = funcs[:fc]   if fc is not None else funcs
        surplus_funcs     = funcs[fc:]   if fc is not None else []
        allocated_classes = classes[:cc] if cc is not None else classes
        surplus_classes   = classes[cc:] if cc is not None else []

        surplus_cache[repo_name] = (surplus_funcs, surplus_classes)

        # One line per repo, after processing. Deliberately omits per-repo
        # function/class counts: a low or zero count here is an internal
        # signal that Pass 3 shortfall redistribution may need to top up
        # the corpus from elsewhere -- showing that number without the
        # context of what happens next would just read as alarming or
        # confusing to a user watching the log.
        _progress(f"[{idx+1}/{total}] Processed {repo_name}", idx + 1, total)

        all_functions.extend(allocated_funcs)
        all_classes.extend(allocated_classes)
        repo_metadata_list.append(meta_dict)
        time.sleep(0.2)

    # ── Pass 3: Shortfall redistribution ─────────────────────────────────────
    # Pull from surplus cache first; only re-clone if cache exhausted.

    func_shortfall  = (config.max_functions - len(all_functions)
                       if config.max_functions is not None else 0)
    class_shortfall = (config.max_classes - len(all_classes)
                       if config.max_classes  is not None else 0)

    if func_shortfall > 0 or class_shortfall > 0:
        _progress(
            f"Pass 3: Filling shortfall "
            f"({func_shortfall} functions, {class_shortfall} classes)..."
        )

        existing_func_keys  = {
            (r.repo, r.file_path, r.start_line) for r in all_functions
        }
        existing_class_keys = {
            (r.repo, r.file_path, r.start_line) for r in all_classes
        }

        # Step 3a: Pull from surplus cache (no re-clone needed)
        for repo_name, (surplus_funcs, surplus_classes) in surplus_cache.items():
            if func_shortfall <= 0 and class_shortfall <= 0:
                break

            new_funcs = [
                r for r in surplus_funcs
                if (r.repo, r.file_path, r.start_line) not in existing_func_keys
            ][:func_shortfall]

            new_classes = [
                r for r in surplus_classes
                if (r.repo, r.file_path, r.start_line) not in existing_class_keys
            ][:class_shortfall]

            all_functions.extend(new_funcs)
            all_classes.extend(new_classes)

            for r in new_funcs:
                existing_func_keys.add((r.repo, r.file_path, r.start_line))
            for r in new_classes:
                existing_class_keys.add((r.repo, r.file_path, r.start_line))

            func_shortfall  -= len(new_funcs)
            class_shortfall -= len(new_classes)

            if new_funcs or new_classes:
                _progress(
                    f"  {repo_name}: +{len(new_funcs)} functions, "
                    f"+{len(new_classes)} classes (from cache)"
                )

        # Step 3b: If still short, re-clone repos with remaining capacity
        # Skip repos proven empty in Pass 2 to avoid wasteful re-clones
        if func_shortfall > 0 or class_shortfall > 0:
            repo_extracted_funcs   = {}
            repo_extracted_classes = {}
            for r in all_functions:
                repo_extracted_funcs[r.repo]   = repo_extracted_funcs.get(r.repo, 0) + 1
            for r in all_classes:
                repo_extracted_classes[r.repo] = repo_extracted_classes.get(r.repo, 0) + 1

            proven_empty_funcs = {
                repo for repo, alloc in func_caps.items()
                if alloc > 0 and repo_extracted_funcs.get(repo, 0) == 0
            }
            proven_empty_classes = {
                repo for repo, alloc in class_caps.items()
                if alloc > 0 and repo_extracted_classes.get(repo, 0) == 0
            }

            def _remaining(repo_name, counts, extracted):
                return max(0, counts.get(repo_name, 0) - extracted.get(repo_name, 0))

            candidate_repos = sorted(
                repos_to_process,
                key=lambda m: -max(
                    _remaining(m.full_name, repo_func_counts,  repo_extracted_funcs),
                    _remaining(m.full_name, repo_class_counts, repo_extracted_classes),
                )
            )

            for repo_meta in candidate_repos:
                if func_shortfall <= 0 and class_shortfall <= 0:
                    break

                repo_name     = repo_meta.full_name
                needs_funcs   = func_shortfall  > 0 and repo_name not in proven_empty_funcs
                needs_classes = class_shortfall > 0 and repo_name not in proven_empty_classes

                if not needs_funcs and not needs_classes:
                    continue

                add_fc = min(func_shortfall,  _remaining(repo_name, repo_func_counts,  repo_extracted_funcs))  if needs_funcs   else 0
                add_cc = min(class_shortfall, _remaining(repo_name, repo_class_counts, repo_extracted_classes)) if needs_classes else 0

                if add_fc <= 0 and add_cc <= 0:
                    continue

                qm = quality_map.get(repo_name)
                extra_fc = (repo_extracted_funcs.get(repo_name,   0) + add_fc) if add_fc > 0 else None
                extra_cc = (repo_extracted_classes.get(repo_name, 0) + add_cc) if add_cc > 0 else None

                funcs, classes, _ = _process_repo(
                    repo_meta, config, qm,
                    func_cap=extra_fc,
                    class_cap=extra_cc,
                )

                new_funcs   = [r for r in funcs   if (r.repo, r.file_path, r.start_line) not in existing_func_keys][:func_shortfall]
                new_classes = [r for r in classes if (r.repo, r.file_path, r.start_line) not in existing_class_keys][:class_shortfall]

                all_functions.extend(new_funcs)
                all_classes.extend(new_classes)

                for r in new_funcs:
                    existing_func_keys.add((r.repo, r.file_path, r.start_line))
                for r in new_classes:
                    existing_class_keys.add((r.repo, r.file_path, r.start_line))

                func_shortfall  -= len(new_funcs)
                class_shortfall -= len(new_classes)

                if new_funcs or new_classes:
                    _progress(
                        f"  {repo_name}: +{len(new_funcs)} functions, "
                        f"+{len(new_classes)} classes (re-cloned)"
                    )

    # ── Phase 4: Deduplication ────────────────────────────────────────────────

    if config.deduplicate:
        _progress(f"Deduplicating (threshold={config.dedup_threshold})...")
        all_functions = deduplicate(all_functions, threshold=config.dedup_threshold)
        all_classes   = deduplicate(all_classes,   threshold=config.dedup_threshold)

    # ── Phase 4b: Final corpus size caps (safety net for edge cases) ─────────
    # These caps are a safety net in case per-repo caps slightly overshoot
    # due to rounding. The main capping happens in Pass 2 above.

    if config.max_functions is not None and len(all_functions) > config.max_functions:
        _progress(
            f"Applying final function cap: {len(all_functions)} → {config.max_functions}"
        )
        all_functions = _stratified_sample(all_functions, config.max_functions)

    if config.max_classes is not None and len(all_classes) > config.max_classes:
        _progress(
            f"Applying final class cap: {len(all_classes)} → {config.max_classes}"
        )
        all_classes = _stratified_sample(all_classes, config.max_classes)

    # ── Phase 5: P(agent-authored) annotation ────────────────────────────────

    if config.annotate_agent_score:
        from sieve.models.agent_detector import AgentCodeDetector

        # Local detector files are used if present here; otherwise they come from the Hub.
        model_dir = Path(__file__).parent / "models" / "artifacts" / "agent-detector"

        try:
            _progress("Loading the agent-authored code detector (downloading from the Hugging Face Hub if needed)...")
            detector = AgentCodeDetector.load(
                model_dir=model_dir,
                hf_token=config.hf_token,
            )
            all_records   = all_functions + all_classes  # type: ignore
            total_records = len(all_records)
            _progress(f"Scoring {total_records} records with the agent-authored code detector...")

            results = detector.score_batch_detailed(
                [r.source_code for r in all_records],
                languages=[r.language for r in all_records],
                kinds=["class" if isinstance(r, ClassRecord) else "function" for r in all_records],
            )

            for record, result in zip(all_records, results):
                if result is None:
                    continue
                record.agent_score            = result.score
                record.agent_score_truncated  = result.truncated
                record.agent_score_reasons    = [reason._asdict() for reason in result.reasons]
                record.agent_score_deep_model = result.deep_model

            scored    = sum(1 for r in results if r is not None)
            truncated = sum(1 for r in results if r is not None and r.truncated)
            _progress(
                f"Agent scoring complete — {scored}/{total_records} records scored, "
                f"{truncated} with only their first 508 code tokens seen by the deep model."
            )
        except Exception as e:
            _progress(f"Agent scoring failed — {e}. Continuing without scores.")

    # ── Phase 6: Export ───────────────────────────────────────────────────────

    _progress(
        f"Extraction complete — {len(all_functions)} functions, "
        f"{len(all_classes)} classes. Exporting..."
    )

    # The waiter saw every phase (quota check, discovery, quality metrics); record the whole run.
    discovery_report.rate_limit_waits = limiter.stats()

    output_paths = export_dataset(
        functions=all_functions,
        classes=all_classes,
        output_dir=config.output_dir,
        export_format=config.export_format,
        config=config.model_dump(mode="json"),
        repo_metadata_list=repo_metadata_list,
        discovery=asdict(discovery_report),
        extraction={
            "skip_dirs": sorted(EXTRACTION_SKIP_DIRS),
            "files_skipped": sum(m.get("extraction_files_skipped", 0) for m in repo_metadata_list),
            "minified_files_skipped": sum(
                m.get("extraction_minified_files_skipped", 0) for m in repo_metadata_list
            ),
        },
    )

    _total_elapsed = _time.time() - _pipeline_start
    _repos_processed = len(repo_metadata_list)
    _rate = (_repos_processed / (_total_elapsed / 60)) if _total_elapsed > 0 else 0

    # Format elapsed time
    if _total_elapsed < 60:
        _elapsed_str = f"{_total_elapsed:.1f}s"
    elif _total_elapsed < 3600:
        _elapsed_str = f"{_total_elapsed/60:.1f}min"
    else:
        _elapsed_str = f"{_total_elapsed/3600:.1f}h"

    _engineered_str = (
        f"{_repos_processed} engineered out of {total_discovered}"
        if config.engineered_only
        else f"{_repos_processed}"
    )

    _summary_msg = (
        f"{_engineered_str} repos mined in {_elapsed_str}. "
        f"Average: {_rate:.1f} repos/min."
    )

    _progress(
        f"Pipeline complete — {_engineered_str} repos mined in {_elapsed_str}. "
        f"Average: {_rate:.1f} repos/min."
    )

    summary = {
        "total_repos_discovered": total_discovered,
        "total_repos_after_quality_filter": len(repos_to_process),
        "total_repos_processed": _repos_processed,
        "total_repos_failed": len(failed_repos),
        "total_functions": len(all_functions),
        "total_classes": len(all_classes),
        "total_agent_scored": count_agent_scored(all_functions) + count_agent_scored(all_classes),
        "total_agent_score_truncated": (
            count_agent_truncated(all_functions) + count_agent_truncated(all_classes)
        ),
        "elapsed_seconds": round(_total_elapsed, 1),
        "pipeline_summary": _summary_msg,
        "failed_repos": failed_repos,
        "output_paths": output_paths,
        "output_dir": config.output_dir,
        "rate_limited": rate_limited,
        "rate_limit_reset": rate_limit_reset.isoformat() if rate_limit_reset else None,
        "repo_metadata": repo_metadata_list,
        # Per-repo counts for charts
        "repo_stats": [
            {
                "repo": m["full_name"],
                "stars": m["stars"],
                "contributors": m["contributors"],
                "functions": sum(1 for f in all_functions if f.repo == m["full_name"]),
                "classes": sum(1 for c in all_classes if c.repo == m["full_name"]),
                "test_suite_present": m["test_suite"]["test_suite_present"],
                "test_confidence": m["test_suite"]["confidence"],
                "age_days": m["age_days"],
                "linter_present": m["style_tools"]["linter_present"],
                "formatter_present": m["style_tools"]["formatter_present"],
                "ai_tool_config_present": m["ai_tool_config"]["ai_tool_config_present"],
                "license": m.get("license_spdx") or "Unknown",
            }
            for m in repo_metadata_list
        ],
    }

    return summary