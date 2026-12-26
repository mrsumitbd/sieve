"""
cli.py

Headless CLI for SIEVE. Useful for scripted runs, cluster jobs,
and reproducibility (config file in, dataset out).

Usage:
    python -m sieve.cli run --config config.json
    python -m sieve.cli run --language Python --start-date 2024-01-01 --end-date 2025-01-01 --min-stars 50
"""

import json
import logging
import os
import sys
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from github.GithubException import RateLimitExceededException
from pydantic import SecretStr, ValidationError
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

load_dotenv()

from sieve.config import SIEVEConfig, Language, Granularity, ExportFormat, reveal_secret
from sieve.core.github_limits import GitHubAuthError, GitHubQuotaError, describe_rate_limit_error, partial_results_message
from sieve.pipeline import run_pipeline

app = typer.Typer(
    name="sieve",
    help="SIEVE — Software Ingestion & Extraction for Verifiable Evaluation",
    add_completion=False,
)
console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


class GranularityChoice(str, Enum):
    FUNCTION = "function"
    CLASS = "class"
    BOTH = "both"


_GRANULARITY_LEVELS = {
    GranularityChoice.FUNCTION: ["function"],
    GranularityChoice.CLASS: ["class"],
    GranularityChoice.BOTH: ["function", "class"],
}

# config field -> environment variable used when the field is not otherwise set
_TOKEN_ENV_VARS = {"github_token": "GITHUB_TOKEN", "hf_token": "HF_TOKEN"}


def _format_validation_error(e: ValidationError) -> str:
    """One line naming each invalid field and the problem, without the pydantic dump."""
    parts = []
    for err in e.errors():
        field = ".".join(str(p) for p in err["loc"]) or "config"
        if err["type"] == "extra_forbidden":
            parts.append(f"{field}: unknown config key")
        else:
            parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def _apply_env_tokens(config: SIEVEConfig) -> None:
    """Fill github_token / hf_token from the environment, only where the config has none."""
    for field, var in _TOKEN_ENV_VARS.items():
        if reveal_secret(getattr(config, field)) is None:
            value = os.environ.get(var)
            if value:
                setattr(config, field, SecretStr(value))


@app.command("run")
def run(
    config_file: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to a JSON config file. When given, all other options are ignored (except the GITHUB_TOKEN / HF_TOKEN env vars, used for tokens the file leaves unset). Unknown keys are an error"
    ),
    language: Optional[str] = typer.Option(None, help="Programming language"),
    start_date: Optional[str] = typer.Option(None, help="Repo creation lower bound (YYYY-MM-DD). E.g. an LLM's release date for contamination-aware evaluation, or any reference date to bound a corpus to a development era (bounds repo age, not the origin of each snippet)."),
    end_date: Optional[str] = typer.Option(None, help="Repo creation upper bound (YYYY-MM-DD). Default: 30 days before today."),
    pushed_since: Optional[str] = typer.Option(None, help="Only repos last pushed to on or after this date (YYYY-MM-DD). With --end-date it selects older repos that are still active. Omit for no push-date filter"),
    min_stars: int = typer.Option(10, help="Minimum stars"),
    min_contributors: int = typer.Option(1, help="Minimum contributors"),
    max_repos: Optional[int] = typer.Option(None, help="Max repos to process. Omit for no cap; otherwise must be >= 1"),
    max_functions: Optional[int] = typer.Option(None, help="Max functions, stratified by repo. Applied before deduplication, whose removals are not replaced, so the final count can be lower. Omit for no cap; otherwise must be >= 1"),
    max_classes: Optional[int] = typer.Option(None, help="Max classes, stratified by repo. Applied before deduplication, whose removals are not replaced, so the final count can be lower. Omit for no cap; otherwise must be >= 1"),
    granularity: GranularityChoice = typer.Option(GranularityChoice.BOTH, help="What to extract: function, class or both"),
    engineered_only: bool = typer.Option(False, help="Apply engineered project filter (Xiao et al., 2025; in the spirit of Reaper, Munaiah et al., 2017)"),
    deduplicate: bool = typer.Option(False, help="Enable MinHash near-duplicate removal"),
    dedup_threshold: float = typer.Option(0.8, help="Dedup similarity threshold (0.0-1.0). Only used with --deduplicate"),
    annotate_agent_score: bool = typer.Option(False, "--annotate-agent-score/--no-annotate-agent-score", help="Annotate each record with P(agent-authored) and the reasons behind it. Downloads the detector on first use; reads HF_TOKEN from the environment if set"),
    export_ast: bool = typer.Option(False, "--export-ast/--no-export-ast", help="Include the full AST JSON in each record; increases file size significantly"),
    output_dir: str = typer.Option("./sieve_output", help="Output directory"),
    export_format: str = typer.Option("jsonl", help="Export format: jsonl, parquet, or both"),
    github_token: Optional[str] = typer.Option(None, help="GitHub PAT. Default: the GITHUB_TOKEN environment variable"),
    wait_for_rate_limit: bool = typer.Option(False, "--wait-for-rate-limit/--no-wait-for-rate-limit", help="When GitHub's rate limit is reached, sleep until it resets and carry on instead of stopping. A wait can last up to an hour; Ctrl-C stops the run (nothing is written until the run ends)"),
):
    """Run the SIEVE pipeline."""
    # Config file takes precedence over individual flags
    if config_file:
        with open(config_file) as f:
            raw = json.load(f)
        try:
            config = SIEVEConfig(**raw)
        except ValidationError as e:
            typer.echo(f"Error: invalid config: {_format_validation_error(e)}", err=True)
            raise typer.Exit(1)
    else:
        if not language:
            console.print("[red]--language is required when not using a config file.[/red]")
            raise typer.Exit(1)
        if not start_date:
            console.print("[red]--start-date is required when not using a config file.[/red]")
            raise typer.Exit(1)

        try:
            from datetime import timedelta
            parsed_start    = date.fromisoformat(start_date)
            _default_end    = date.today() - timedelta(days=30)
            parsed_end      = date.fromisoformat(end_date) if end_date else _default_end
            parsed_pushed   = date.fromisoformat(pushed_since) if pushed_since else None
        except ValueError as e:
            console.print(f"[red]Invalid date format: {e}. Use YYYY-MM-DD.[/red]")
            raise typer.Exit(1)

        try:
            config = SIEVEConfig(
                language=language,
                start_date=parsed_start,
                end_date=parsed_end,
                pushed_since=parsed_pushed,
                min_stars=min_stars,
                min_contributors=min_contributors,
                max_repos=max_repos,
                max_functions=max_functions,
                max_classes=max_classes,
                granularity=_GRANULARITY_LEVELS[granularity],
                engineered_only=engineered_only,
                deduplicate=deduplicate,
                dedup_threshold=dedup_threshold,
                annotate_agent_score=annotate_agent_score,
                export_ast=export_ast,
                output_dir=output_dir,
                export_format=export_format,
                github_token=github_token,
                wait_for_rate_limit=wait_for_rate_limit,
            )
        except ValidationError as e:
            typer.echo(f"Error: invalid config: {_format_validation_error(e)}", err=True)
            raise typer.Exit(1)

    _apply_env_tokens(config)

    console.print(f"\n[bold cyan]🔬 SIEVE[/bold cyan] — starting pipeline\n")
    console.print_json(config.model_dump_json(indent=2))
    console.print()

    def progress_callback(msg: str, current: int, total: int):
        if total > 0:
            console.print(f"  [{current}/{total}] {msg}")
        else:
            console.print(f"  {msg}")

    try:
        summary = run_pipeline(config, progress_callback=progress_callback)
    except (RateLimitExceededException, GitHubQuotaError, GitHubAuthError) as e:
        typer.echo(f"Error: {describe_rate_limit_error(e, bool(config.github_token))}", err=True)
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"\n[red]Pipeline failed: {e}[/red]")
        raise typer.Exit(1)

    # Print summary table
    console.print("\n[bold green]✓ Pipeline complete[/bold green]\n")
    table = Table(title="SIEVE Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Repos Discovered",  str(summary["total_repos_discovered"]))
    table.add_row("Repos Processed",   str(summary["total_repos_processed"]))
    table.add_row("Repos Failed",      str(summary["total_repos_failed"]))
    table.add_row("Functions Extracted", str(summary["total_functions"]))
    table.add_row("Classes Extracted",   str(summary["total_classes"]))
    if config.annotate_agent_score:
        table.add_row("Agent Scores",           str(summary.get("total_agent_scored", 0)))
        table.add_row("Agent Scores Truncated", str(summary.get("total_agent_score_truncated", 0)))
    console.print(table)
    if config.annotate_agent_score and summary.get("total_agent_scored"):
        from sieve.models.agent_detector import LIMITATIONS
        typer.echo(f"Note on agent_score: {LIMITATIONS}")

    if summary.get("rate_limited"):
        typer.echo(
            "Warning: " + partial_results_message(summary.get("rate_limit_reset"), bool(config.github_token)),
            err=True,
        )

    console.print("\n[bold]Output files:[/bold]")
    for label, path in summary["output_paths"].items():
        console.print(f"  {label}: {path}")

    if summary["failed_repos"]:
        console.print(f"\n[yellow]Failed repos ({len(summary['failed_repos'])}):[/yellow]")
        for r in summary["failed_repos"]:
            console.print(f"  {r}")


@app.command("validate-config")
def validate_config(config_file: Path = typer.Argument(..., help="Path to JSON config file")):
    """Validate a SIEVE config file without running the pipeline."""
    try:
        with open(config_file) as f:
            raw = json.load(f)
        config = SIEVEConfig(**raw)
        console.print("[green]✓ Config is valid[/green]")
        console.print_json(config.model_dump_json(indent=2))
    except ValidationError as e:
        typer.echo(f"✗ Config invalid: {_format_validation_error(e)}", err=True)
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]✗ Config invalid: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()