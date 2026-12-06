"""Record the compute behind a results directory, for the paper's compute statement.

CPU: every job of every run of the "Probe (CPU)" GitHub Actions workflow, failed and cancelled runs included
(GitHub-hosted 4-vCPU runners). GPU: the Kaggle jobs whose outputs were pulled into ``outputs/kaggle/`` (two T4s
each, except the jobs named with ``--kaggle-cpu-job``); the wall time is the last timestamp of the job's log.

    python scripts/compute_usage.py --results results/v1 --kaggle-cpu-job phi-diag

Writes ``<results>/compute.json``; ``nopeeking report`` turns it into ``\\Compute...`` macros.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path


def _gh(path: str) -> list[dict]:
    out = subprocess.run(
        ["gh", "api", "--paginate", path], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout
    # --paginate concatenates one JSON object per page
    dec, pages, i = json.JSONDecoder(), [], 0
    while i < len(out):
        obj, i = dec.raw_decode(out, i)
        pages.append(obj)
        while i < len(out) and out[i].isspace():
            i += 1
    return pages


def _hours(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 0.0
    t = datetime.fromisoformat(b.replace("Z", "+00:00")) - datetime.fromisoformat(a.replace("Z", "+00:00"))
    return max(t.total_seconds(), 0.0) / 3600


def cpu_usage(repo: str, workflow: str = "probe.yml") -> dict:
    runs = [
        r
        for p in _gh(f"repos/{repo}/actions/workflows/{workflow}/runs?per_page=100")
        for r in p["workflow_runs"]
    ]
    jobs = [
        j
        for r in runs
        for p in _gh(f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100")
        for j in p["jobs"]
    ]
    return {
        "runs": len(runs),
        "jobs": len(jobs),
        "runner_hours": sum(_hours(j.get("started_at"), j.get("completed_at")) for j in jobs),
        "runner": "GitHub-hosted ubuntu-latest, 4 vCPU",
    }


def kaggle_usage(kaggle_dir: Path, cpu_jobs: set[str]) -> tuple[dict, dict]:
    """(GPU jobs, CPU jobs): wall hours of every pulled Kaggle job, split by the machine it ran on."""
    gpu, cpu = {}, {}
    for log in sorted(kaggle_dir.glob("*/nopeeking-*.log")):
        rows = json.loads(log.read_text(encoding="utf-8"))
        times = [r["time"] for r in rows if isinstance(r, dict) and "time" in r]
        if times:
            (cpu if log.parent.name in cpu_jobs else gpu)[log.parent.name] = max(times) / 3600
    return (
        {"jobs": gpu, "wall_hours": sum(gpu.values()), "machine": "Kaggle, 2x NVIDIA T4 (16 GB)"},
        {"jobs": cpu, "wall_hours": sum(cpu.values()), "machine": "Kaggle CPU session"},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/v1")
    ap.add_argument("--repo", default="KvnFltr/no-peeking")
    ap.add_argument("--kaggle-dir", default="outputs/kaggle")
    ap.add_argument(
        "--kaggle-cpu-job", action="append", default=[], help="pulled Kaggle job that ran without GPU"
    )
    a = ap.parse_args()
    gpu, kaggle_cpu = kaggle_usage(Path(a.kaggle_dir), set(a.kaggle_cpu_job))
    usage = {"cpu": cpu_usage(a.repo), "gpu": gpu, "kaggle_cpu": kaggle_cpu}
    out = Path(a.results) / "compute.json"
    out.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(usage, indent=2))


if __name__ == "__main__":
    main()
