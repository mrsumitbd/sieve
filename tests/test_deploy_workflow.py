"""
tests/test_deploy_workflow.py

Deploying to the Hugging Face Space must depend on the CI tests: sync_to_hf.yml
calls ci.yml, and its sync job runs only if that call succeeds.

The workflows are read as text because PyYAML is not a declared dependency.
"""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _read(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def _jobs(name: str) -> dict[str, str]:
    """Map each job id of a workflow to the text of its block."""
    _, _, body = _read(name).partition("\njobs:\n")
    parts = re.split(r"^  ([\w-]+):[ \t]*\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


def test_ci_can_be_called_by_other_workflows():
    triggers = _read("ci.yml").partition("\njobs:\n")[0]
    assert re.search(r"^  workflow_call:", triggers, flags=re.MULTILINE)


def test_every_job_that_deploys_needs_the_ci_tests():
    jobs = _jobs("sync_to_hf.yml")
    callers = [j for j, text in jobs.items() if re.search(r"^    uses: \./\.github/workflows/ci\.yml\s*$", text, re.MULTILINE)]
    deployers = {j: text for j, text in jobs.items() if "git push" in text}
    assert len(callers) == 1, list(jobs)
    assert deployers, list(jobs)
    for job, text in deployers.items():
        assert re.search(rf"^    needs: {callers[0]}\s*$", text, re.MULTILINE), job
        # `if: always()` and the like would run the job after failed tests
        assert not re.search(r"^    if:", text, re.MULTILINE), job
