"""Pre-registered paired comparisons of post-trained students on the post-cutoff test (RQ2, RQ3).

Every comparison is A - B on the same filings: the AUC, Brier and ECE differences with a paired bootstrap over
test filings (95% interval). A method trained with several seeds enters as the seed average of each metric,
computed inside every bootstrap draw, so the interval reflects which filings were drawn; the spread across
seeds is reported next to it. The untrained student is the zero-shot probe of the same base model, compared on
the filings that probe scored. Rows from ``EXPLORATORY`` were added after the results were seen and are flagged.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nopeeking.config import DataConfig
from nopeeking.eval.probe import model_slug
from nopeeking.eval.scaling import _auc_rows, _interval

log = logging.getLogger(__name__)

# (key, A, B, question); A and B are method names (run name before "-<student>"), "zero_shot" (the untrained
# student) or "start" (the single run whose adapter A was trained from, its ``init_adapter``)
COMPARISONS = [
    ("hindsight_vs_control", "sft_hindsight", "sft_control", "Hindsight vs control rationales (RQ2)"),
    ("hindsight_vs_direct", "sft_hindsight", "sft_direct", "Hindsight rationales vs direct labels (RQ2)"),
    ("control_vs_direct", "sft_control", "sft_direct", "Control rationales vs direct labels (RQ2)"),
    ("hindsight_vs_zero_shot", "sft_hindsight", "zero_shot", "Hindsight SFT vs untrained student (RQ2)"),
    ("direct_vs_zero_shot", "sft_direct", "zero_shot", "Direct-label SFT vs untrained student (RQ2)"),
    ("dpo_vs_sft", "dpo", "sft_hindsight", "DPO vs hindsight SFT (RQ3)"),
    ("grpo_outcome_vs_sft", "grpo_outcome", "sft_hindsight", "GRPO, outcome reward vs hindsight SFT (RQ3)"),
    ("grpo_grounded_vs_sft", "grpo_grounded", "sft_hindsight", "GRPO, + grounding vs hindsight SFT (RQ3)"),
    ("grpo_full_vs_sft", "grpo_full", "sft_hindsight", "GRPO, + grounding + format vs hindsight SFT (RQ3)"),
]
# Added after the RQ3 results were seen (pre-registration changelog, 2026-12-07): the pre-registered RQ3 rows
# compare with the seed average of hindsight SFT, but DPO and GRPO all start from one of its runs (seed 0).
EXPLORATORY = [
    ("dpo_vs_start", "dpo", "start", "DPO vs its seed-0 start (expl.)"),
    ("grpo_outcome_vs_start", "grpo_outcome", "start", "GRPO, outcome reward vs seed-0 start (expl.)"),
    ("grpo_grounded_vs_start", "grpo_grounded", "start", "GRPO, + grounding vs seed-0 start (expl.)"),
    ("grpo_full_vs_start", "grpo_full", "start", "GRPO, + grounding + format vs seed-0 start (expl.)"),
]
METRICS = ("auc", "brier", "ece")


def _ece_rows(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Row-wise ``metrics.ece`` for (draws x filings) matrices."""
    rows, n = p.shape
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1) + n_bins * np.arange(rows)[:, None]
    size = rows * n_bins
    diff = np.bincount(b.ravel(), weights=(y - p).ravel(), minlength=size).reshape(rows, n_bins)
    return np.abs(diff).sum(axis=1) / n


def _row_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, np.ndarray]:
    return {"auc": _auc_rows(y, p), "brier": ((p - y) ** 2).mean(axis=1), "ece": _ece_rows(y, p)}


def _seed_mean(
    y: np.ndarray, preds: list[np.ndarray], idx: np.ndarray, chunk: int = 250
) -> dict[str, np.ndarray]:
    """Seed-averaged metrics for every row of bootstrap indices ``idx`` (in chunks, to bound memory)."""
    parts = []
    for s in range(0, len(idx), chunk):
        sub = idx[s : s + chunk]
        per_seed = [_row_metrics(y[sub], p[sub]) for p in preds]
        parts.append({k: np.mean([m[k] for m in per_seed], axis=0) for k in METRICS})
    return {k: np.concatenate([q[k] for q in parts]) for k in METRICS}


def _methods(cfg: DataConfig) -> dict[tuple[str, str], dict]:
    """(method, student) -> runs (one per seed) with their test predictions."""
    root = cfg.run_results_dir
    out: dict[tuple[str, str], dict] = {}
    for path in sorted((root / "methods").glob("*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        pred = root / "predictions" / f"adapter__{res['run']}.parquet"
        if not pred.exists():
            log.warning("compare: no predictions for %s", res["run"])
            continue
        method, _, student = re.sub(r"-s\d+$", "", res["run"]).partition("-")
        d = out.setdefault(
            (method, student), {"runs": [], "preds": [], "seed_metrics": [], "config": res["config"]}
        )
        d["runs"].append(res["run"])
        d["preds"].append(pd.read_parquet(pred).set_index("id")["p_up"])
        d["seed_metrics"].append({k: res["metrics"].get("test_post", {}).get(k) for k in METRICS})
    return out


def _run_config(config_path: str) -> dict | None:
    try:
        return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    except OSError:
        return None


def _start(methods: dict[tuple[str, str], dict], config_path: str) -> dict | None:
    """The single run whose adapter this method was trained from (its ``init_adapter``), if it was evaluated."""
    run = _run_config(config_path)
    init = (run or {}).get("init_adapter")
    if not init:
        return None
    name = Path(init).name
    for d in methods.values():
        if name in d["runs"]:
            return {"runs": [name], "preds": [d["preds"][d["runs"].index(name)]], "seed_metrics": []}
    return None


def _zero_shot(cfg: DataConfig, config_path: str) -> pd.Series | None:
    run = _run_config(config_path)
    if run is None:
        return None
    path = cfg.run_results_dir / "predictions" / f"probe__{model_slug(run['base_model'])}__512.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    return df[df["variant"] == "original"].set_index("id")["p_up"]


def compare_methods(cfg: DataConfig, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    methods = _methods(cfg)
    labels = pd.read_parquet(cfg.dataset_path, columns=["id", "split", "y_up"])
    labels = labels[labels["split"] == "test_post"].set_index("id")["y_up"]
    out = []
    plan = [(*c, True) for c in COMPARISONS] + [(*c, False) for c in EXPLORATORY]
    for key, a, b, question, pre_registered in plan:
        for (method, student), da in sorted(methods.items()):
            if method != a:
                continue
            if b == "zero_shot":
                zs = _zero_shot(cfg, da["config"])
                if zs is None:
                    continue
                db = {"runs": ["zero-shot"], "preds": [zs], "seed_metrics": []}
            elif b == "start":
                db = _start(methods, da["config"])
                if db is None:
                    continue
            elif (b, student) in methods:
                db = methods[(b, student)]
            else:
                continue
            ids = labels.index
            for s in [*da["preds"], *db["preds"]]:
                ids = ids.intersection(s.index)
            ids = ids.sort_values()
            y = labels.loc[ids].to_numpy().astype(float)
            pa = [s.loc[ids].to_numpy().astype(float) for s in da["preds"]]
            pb = [s.loc[ids].to_numpy().astype(float) for s in db["preds"]]
            rng = np.random.default_rng(seed)
            idx = np.vstack([np.arange(len(ids)), rng.integers(0, len(ids), (n_boot, len(ids)))])
            ma, mb = _seed_mean(y, pa, idx), _seed_mean(y, pb, idx)
            row: dict = {
                "key": key,
                "question": question,
                "a": da["runs"],
                "b": db["runs"],
                "student": student,
                "n": len(ids),
                "pre_registered": pre_registered,
            }
            for k in METRICS:
                diff = ma[k] - mb[k]
                row[f"a_{k}"], row[f"b_{k}"] = float(ma[k][0]), float(mb[k][0])
                row[f"{k}_diff"] = float(diff[0])
                row[f"{k}_diff_lo"], row[f"{k}_diff_hi"] = _interval(diff[1:])
                vals = [m[k] for m in da["seed_metrics"] if m.get(k) is not None]
                if len(vals) > 1:
                    row[f"a_{k}_seed_min"], row[f"a_{k}_seed_max"] = float(min(vals)), float(max(vals))
            out.append(row)
    return out
