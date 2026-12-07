"""LaTeX tables and macros for the paper, generated from ``results/`` (never edited by hand)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

from nopeeking.config import SPLIT_ORDER, DataConfig

DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
SPLIT_TEX = {
    "train": "Train (2018--22)",
    "test_pre": "Pre-cutoff test (2023)",
    "val": "Validation (2024)",
    "test_post": "Post-cutoff test (2025-07+)",
}
METHOD_TEX = {
    "majority": "Majority class",
    "event_type_prior": "Event-type prior",
    "tfidf_lr": "TF-IDF + LR",
    "tfidf_lr_anon": "TF-IDF + LR (anonymized input)",
    "finbert_zero_shot": "FinBERT (zero-shot)",
}


def tex(s: str) -> str:
    for a, b in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("_", r"\_"),
        ("#", r"\#"),
        ("$", r"\$"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        s = s.replace(a, b)
    return s


def macro_name(*parts: str) -> str:
    text = " ".join(parts)
    text = re.sub(r"\d", lambda m: " " + DIGITS[int(m.group(0))] + " ", text)
    words = re.split(r"[^A-Za-z]+", text)
    return "".join(w[:1].upper() + w[1:] for w in words if w)


def num(x: float | None, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def ci(block: dict, key: str, nd: int = 3) -> str:
    v = block.get(key)
    if v is None:
        return "--"
    return f"{num(v, nd)} {{\\scriptsize [{num(block.get(f'{key}_lo'), nd)}, {num(block.get(f'{key}_hi'), nd)}]}}"


def dataset_table(df: pd.DataFrame) -> str:
    rows = []
    for split in SPLIT_ORDER:
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        shares = sub["event_type"].value_counts(normalize=True)
        rows.append(
            f"{SPLIT_TEX[split]} & {len(sub):,} & {sub['cik'].nunique():,} & "
            + " & ".join(
                f"{100 * shares.get(e, 0):.0f}" for e in ("earnings", "deal", "exec_change", "other")
            )
            + f" & {sub['y_up'].mean():.3f} \\\\"
        )
    head = (
        "\\begin{tabular}{lrrrrrrr}\n\\toprule\nSplit & Filings & Firms & Earn.\\,\\% & Deal\\,\\% & "
        "Exec.\\,\\% & Other\\,\\% & Up-rate \\\\\n\\midrule\n"
    )
    return head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"


def short_model(name: str) -> str:
    """Hub id without its organisation (``Qwen/Qwen3-4B`` -> ``Qwen3-4B``), for tables that must fit the page."""
    return re.sub(r"^[^/\s]+/", "", name)


def main_table(rows: list[tuple[str, dict]]) -> str:
    lines = []
    for name, m in rows:
        t = m.get("test_post")
        if not t:
            continue
        port = m.get("portfolio", {})
        lines.append(
            f"{tex(METHOD_TEX.get(name, short_model(name)))} & {ci(t, 'auc')} & {ci(t, 'brier')} & {num(t.get('ece'))} & "
            f"{ci(t, 'rank_ic')} & {ci(port, 'sharpe', 2) if port else '--'} \\\\"
        )
    head = (
        "\\begin{tabular}{lccccc}\n\\toprule\nMethod & AUC & Brier & ECE & Rank IC & Sharpe \\\\\n\\midrule\n"
    )
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def probe_table(gaps: list[tuple[str, dict]]) -> str:
    lines = [
        f"{tex(short_model(n))} & {ci(g, 'pre_orig')} & {ci(g, 'pre_anon')} & {ci(g, 'post_orig')} & "
        f"{ci(g, 'post_anon')} & {ci(g, 'did')} \\\\"
        for n, g in gaps
    ]
    head = (
        "\\begin{tabular}{lccccc}\n\\toprule\n& \\multicolumn{2}{c}{Pre-cutoff (2023)} & "
        "\\multicolumn{2}{c}{Post-cutoff (2025-07+)} & \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Model & Original & Anonymized & Original & Anonymized & DiD \\\\\n\\midrule\n"
    )
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


POSTTRAIN_TEX = {
    "sft_direct": "SFT, direct labels",
    "sft_control": "SFT, control rationales",
    "sft_hindsight": "SFT, hindsight rationales",
    "dpo": "DPO (from hindsight SFT)",
    "grpo_outcome": "GRPO, outcome reward",
    "grpo_grounded": "GRPO, + grounding",
    "grpo_full": "GRPO, + grounding + format",
}


def group_runs(trained: list[dict]) -> dict[str, list[dict]]:
    """Runs grouped by configuration (the ``-s<seed>`` suffix removed), in the order of ``POSTTRAIN_TEX``."""
    groups: dict[str, list[dict]] = {}
    for t in trained:
        groups.setdefault(re.sub(r"-s\d+$", "", t["run"]), []).append(t)
    order = list(POSTTRAIN_TEX)

    def key(base: str) -> tuple[int, str]:
        m = base.partition("-")[0]
        return (order.index(m) if m in order else len(order), base)

    return {b: groups[b] for b in sorted(groups, key=key)}


def seed_stats(runs: list[dict], metric: str, split: str = "test_post") -> tuple[float, float, float] | None:
    """Mean, min and max over seeds of one test metric."""
    vals = [r["metrics"].get(split, {}).get(metric) for r in runs]
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals), min(vals), max(vals)) if vals else None


def posttrain_table(trained: list[dict]) -> str:
    def metric(runs: list[dict], k: str) -> str:
        st = seed_stats(runs, k)
        if st is None:
            return "--"
        mean, lo, hi = st
        return f"{num(mean)} {{\\scriptsize [{num(lo)}, {num(hi)}]}}" if len(runs) > 1 else num(mean)

    def avg(runs: list[dict], k: str, nd: int = 2, scale: float = 1.0) -> str:
        vals = [r[k] * scale for r in runs if r.get(k) is not None]
        return num(sum(vals) / len(vals), nd) if vals else "--"

    lines = []
    for base, runs in group_runs(trained).items():
        method = base.partition("-")[0]
        lines.append(
            f"{tex(POSTTRAIN_TEX.get(method, base))} & {len(runs)} & {metric(runs, 'auc')} & "
            f"{metric(runs, 'brier')} & {metric(runs, 'ece')} & {avg(runs, 'parse_failure_rate')} & "
            f"{avg(runs, 'fact_precision_mean')} & {avg(runs, 'leak_rate')} & "
            f"{avg(runs, 'train_runtime_s', 0, 1 / 60)} \\\\"
        )
    head = (
        "\\begin{tabular}{lrccccccr}\n\\toprule\nMethod & Seeds & AUC & Brier & ECE & Parse fail. & Fact prec. & "
        "Leak & Train min \\\\\n\\midrule\n"
    )
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def compare_table(comparisons: list[dict]) -> str:
    """Pre-registered rows first, then a rule and the exploratory ones."""
    lines = []
    for i, c in enumerate(comparisons):
        if i and not c.get("pre_registered", True) and comparisons[i - 1].get("pre_registered", True):
            lines.append("\\midrule")
        lines.append(
            f"{tex(c['question'])} & {c['n']:,} & {ci(c, 'auc_diff')} & {ci(c, 'brier_diff')} & "
            f"{ci(c, 'ece_diff')} \\\\"
        )
    head = (
        "\\begin{tabular}{lrccc}\n\\toprule\nComparison (A $-$ B) & $n$ & $\\Delta$AUC & $\\Delta$Brier & "
        "$\\Delta$ECE \\\\\n\\midrule\n"
    )
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def hparams_table(config_dir: str | Path = "configs/train") -> str:
    """Training hyperparameters, read from the run configs themselves (one row per method)."""
    import yaml

    d = Path(config_dir)
    lines = []
    for method, label in POSTTRAIN_TEX.items():
        path = d / f"{method}.yaml"
        if not path.exists():
            continue
        run = yaml.safe_load(path.read_text(encoding="utf-8"))
        t, lc = run.get("train", {}), run.get("lora", {})
        steps = str(t["max_steps"]) if t.get("max_steps") else f"{t.get('epochs', 1)} epoch"
        if "grpo" in run:
            g = run["grpo"]
            batch = f"{t['batch_size'] * t['grad_accum'] // g['num_generations']} $\\times$ {g['num_generations']}"
            rewards = ", ".join(f"{k} {v:g}" for k, v in run.get("rewards", {}).items())
            extra = f"rewards: {rewards}; $T$ {g['temperature']:g}, KL $\\beta$ {g['beta']:g}"
        elif "beta" in run:
            batch = f"{t['batch_size'] * t['grad_accum']} pairs"
            extra = f"$\\beta$ {run['beta']:g}"
        else:
            batch = str(t["batch_size"] * t["grad_accum"])
            extra = "Yes/No answer token" if run.get("data") == "direct_label" else "rationale and answer"
        init = "hindsight SFT" if run.get("init_adapter") else "base"
        lr = re.sub(r"e-0*", "e-", f"{t['learning_rate']:.0e}")  # 1e-04 -> 1e-4
        lines.append(
            f"{tex(label)} & {init} & {lr} & {batch} & {steps} & "
            f"{lc.get('r', 16)}/{lc.get('alpha', 32)} & {extra} \\\\"
        )
    head = (
        # the last column wraps, so the table keeps its font size instead of being scaled down to the text width
        "\\begin{tabular}{llcccc>{\\raggedright\\arraybackslash}p{4.3cm}}\n\\toprule\n"
        "Method & Init. & LR & Batch & Steps & LoRA $r$/$\\alpha$ & "
        "Target / objective \\\\\n\\midrule\n"
    )
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def filterlog_table(flog: list[dict]) -> str:
    def fmt(x: int | None) -> str:
        return "" if x is None else f"{x:,}"

    lines = [f"{tex(s['step'])} & {fmt(s['n_before'])} & {fmt(s['n_after'])} \\\\" for s in flog]
    head = "\\begin{tabular}{lrr}\n\\toprule\nStep & Before & After \\\\\n\\midrule\n"
    return head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"


def prompts_tex() -> str:
    from nopeeking.prompts import REASONING_INSTRUCTIONS, SYSTEM, direct_question

    def box(title: str, body: str) -> str:
        # \small monospace fits ~84 characters in the 5.5in NeurIPS text width; wrap below that
        return (
            f"\\paragraph{{{title}}}\n{{\\small\n\\begin{{verbatim}}\n{_wrap(body)}\n\\end{{verbatim}}\n}}\n"
        )

    return (
        box("System prompt", SYSTEM)
        + box("Direct question (probe, direct-label SFT)", direct_question(3))
        + box("Reasoning instructions (rationales, reasoning students)", REASONING_INSTRUCTIONS)
    )


def _wrap(text: str, width: int = 80) -> str:
    import textwrap

    return "\n".join(textwrap.fill(line, width) if line else "" for line in text.split("\n"))


def write_latex(
    cfg: DataConfig,
    method_rows: list[tuple[str, dict]],
    gaps: list[tuple[str, dict]],
    trained: list[dict],
    stats: dict,
    flog: list[dict],
    extra: dict[str, str] | None = None,
    comparisons: list[dict] | None = None,
) -> list[Path]:
    out = cfg.run_results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg.dataset_path, columns=["split", "cik", "event_type", "y_up"])
    tables = {
        "dataset": dataset_table(df),
        "main": main_table(method_rows),
        "probe": probe_table(gaps),
        "posttrain": posttrain_table(trained),
        "compare": compare_table(comparisons or []),
        "filterlog": filterlog_table(flog),
        "prompts": prompts_tex(),
        "hparams": hparams_table(),
    }
    written = []
    for name, body in tables.items():
        path = out / f"{name}.tex"
        path.write_text("% Auto-generated by `nopeeking report`. Do not edit.\n" + body, encoding="utf-8")
        written.append(path)

    macros: dict[str, str] = {}

    def add(name: str, value: str) -> None:
        macros.setdefault(macro_name(name), value)

    add("N Filings", f"{stats['n']:,}")
    add("N Firms", f"{df['cik'].nunique():,}")
    for split, n in stats["splits"].items():
        add(f"N {split}", f"{n:,}")
    pool = next((s["n_after"] for s in flog if s["step"].startswith("one filing per firm")), None)
    if pool is not None:
        add("N Pool", f"{pool:,}")
    universe = next((s["n_after"] for s in flog if s["step"].startswith("universe firms")), None)
    if universe is not None:
        add("N Universe", f"{universe:,}")
    for name, m in method_rows:
        for split in ("test_post", "test_pre", "val"):
            for metric in ("auc", "auc_lo", "auc_hi", "acc", "brier", "ece", "rank_ic"):
                if split in m and metric in m[split]:
                    add(f"{name} {split} {metric}", num(m[split][metric]))
        if "portfolio" in m and "sharpe" in m["portfolio"]:
            for k in ("sharpe", "sharpe_lo", "sharpe_hi"):
                add(f"{name} {k}", num(m["portfolio"][k], 2))
    for name, g in gaps:
        for k, v in g.items():
            add(f"{name} gap {k}", num(v))
    add("Post Train N Runs", str(len(trained)))
    for base, runs in group_runs(trained).items():
        method = base.partition("-")[0]
        add(f"Post {method} n seeds", str(len(runs)))
        for k in ("auc", "brier", "ece"):
            st = seed_stats(runs, k)
            if st is not None:
                add(f"Post {method} {k}", num(st[0]))
                add(f"Post {method} {k} seed min", num(st[1]))
                add(f"Post {method} {k} seed max", num(st[2]))
        for k in ("parse_failure_rate", "fact_precision_mean", "leak_rate"):
            vals = [r[k] for r in runs if r.get(k) is not None]
            if vals:
                add(f"Post {method} {k}", num(sum(vals) / len(vals)))
    for t in trained:
        for k in ("parse_failure_rate", "fact_precision_mean", "leak_rate"):
            if t.get(k) is not None:
                add(f"{t['run']} {k}", num(t[k]))
    for name, value in (extra or {}).items():
        add(name, value)
    path = cfg.run_results_dir / "macros.tex"
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
    path.write_text(
        "% Auto-generated by `nopeeking report`. Do not edit by hand.\n" + body + "\n", encoding="utf-8"
    )
    written.append(path)
    return written


def load_trained(cfg: DataConfig) -> list[dict]:
    return [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((cfg.run_results_dir / "methods").glob("*.json"))
    ]
