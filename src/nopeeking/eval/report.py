"""Everything a human reads is generated here from ``results/`` -- never typed by hand.

Outputs: ``results/<name>/summary.md``, ``results/<name>/macros.tex`` (for the paper),
``results/<name>/figures/hero.png`` and the README block between the RESULTS markers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from nopeeking.config import DataConfig

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
SCALING_FILE = "scaling.json"
COMPARE_FILE = "comparisons.json"

# Reference categorical palette (validated: CVD ΔE 24.7, contrast >= 3:1 on #fcfcfb).
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

SPLIT_LABELS = {
    "train": "train (2018-22)",
    "test_pre": "pre-cutoff test (2023)",
    "val": "val (2024)",
    "test_post": "post-cutoff test (2025-07+)",
}


def _f(x: float | None, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.{nd}f}"


def _ci(block: dict, key: str, nd: int = 3) -> str:
    return f"{_f(block.get(key), nd)} [{_f(block.get(f'{key}_lo'), nd)}, {_f(block.get(f'{key}_hi'), nd)}]"


def _load(cfg: DataConfig) -> tuple[dict, dict, dict[str, dict], list[dict]]:
    root = cfg.run_results_dir
    stats = json.loads((cfg.dataset_dir / "stats.json").read_text(encoding="utf-8"))
    flog = json.loads((cfg.dataset_dir / "filter_log.json").read_text(encoding="utf-8"))
    base_path = root / "baselines.json"
    baselines = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    probes = {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "probe").glob("*.json"))
    }
    trained = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "methods").glob("*.json"))]
    if trained:  # post-trained adapters (nopeeking eval-adapter) are listed after the baselines
        baselines = {
            **baselines,
            "methods": {
                **baselines.get("methods", {}),
                **{f"{t['run']} (post-trained)": t["metrics"] for t in trained},
            },
        }
    return stats, baselines, probes, flog


def _method_rows(baselines: dict, probes: dict[str, dict]) -> list[tuple[str, dict]]:
    rows = [(name, m) for name, m in baselines.get("methods", {}).items()]
    rows += [(f"{p['model']} (zero-shot)", p["metrics"]["original"]) for p in probes.values()]
    return rows


def _model_meta() -> dict[str, dict]:
    path = Path("configs/models.yaml")
    if not path.exists():
        return {}
    import yaml

    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("models", {})


def leaderboard_md(baselines: dict, probes: dict[str, dict]) -> list[str]:
    """Models ranked by post-cutoff AUC (the number that cannot be inflated by memory), with their DiD."""
    meta = _model_meta()
    rows = []
    for p in probes.values():
        post = p["metrics"]["original"].get("test_post", {})
        if not post:
            continue
        m = meta.get(p["model"], {})
        gap = p.get("gap", {}).get("auc", {})
        rows.append((post.get("auc", float("nan")), p["model"], m, post, gap))
    tfidf = baselines.get("methods", {}).get("tfidf_lr", {}).get("test_post")
    if tfidf:
        rows.append(
            (
                tfidf["auc"],
                "TF-IDF + LR (trained on 2018-22)",
                {},
                tfidf,
                baselines.get("tfidf_lr_gap", {}).get("auc", {}),
            )
        )
    if not rows:
        return []
    rows.sort(key=lambda r: -r[0] if r[0] == r[0] else 0)
    out = [
        "### Leaderboard: post-cutoff test",
        "",
        "Ranked by AUC on filings published after every model's release (unseen by construction). "
        "DiD > 0 means the model does better on pre-cutoff filings only when it can see who and when: recall.",
        "",
        "| # | model | released | params | AUC post-cutoff [95% CI] | Brier | DiD (memorization) [95% CI] |",
        "|---:|---|---|---:|---|---|---|",
    ]
    for i, (_, name, m, post, gap) in enumerate(rows, 1):
        params = f"{m['params_b']}B" if "params_b" in m else ""
        out.append(
            f"| {i} | {name} | {m.get('released', '')} | {params} | {_ci(post, 'auc')} | {_f(post.get('brier'))} "
            f"| {_ci(gap, 'did') if gap else '–'} |"
        )
    return [*out, ""]


def markdown_summary(cfg: DataConfig) -> str:
    stats, baselines, probes, flog = _load(cfg)
    lines = leaderboard_md(baselines, probes)
    lines += [
        f"Dataset `{cfg.name}`: {stats['n']} filings, {stats['first_filing']} to {stats['last_filing']}. "
        f"Split sizes: " + ", ".join(f"{k} {v}" for k, v in stats["splits"].items()) + ".",
        "",
    ]
    lines += ["**Filter log**", "", "| step | before | after | note |", "|---|---:|---:|---|"]
    lines += [
        f"| {s['step']} | {'' if s['n_before'] is None else s['n_before']} | {s['n_after']} | {s['note']} |"
        for s in flog
    ]
    lines += [
        "",
        "**Share of filings followed by a 3-day outperformance (y_up = 1)**: "
        + ", ".join(f"{k} {v:.3f}" for k, v in stats["up_rate_by_split"].items()),
        "",
    ]

    for split in ("test_post", "test_pre", "val"):
        rows = [(n, m[split]) for n, m in _method_rows(baselines, probes) if split in m]
        if not rows:
            continue
        lines += [
            f"**{SPLIT_LABELS[split]}**: metric [95% bootstrap CI]",
            "",
            "| method | n | AUC | balanced acc. | acc. | Brier | ECE | rank IC |",
            "|---|---:|---|---|---|---|---:|---|",
        ]
        lines += [
            f"| {n} | {m['n']} | {_ci(m, 'auc')} | {_ci(m, 'bal_acc')} | {_ci(m, 'acc')} | "
            f"{_ci(m, 'brier')} | {_f(m['ece'])} | {_ci(m, 'rank_ic')} |"
            for n, m in rows
        ]
        lines.append("")

    gaps = [("TF-IDF + LR (control, trained <= 2022)", baselines.get("tfidf_lr_gap", {}))]
    gaps += [(p["model"], p.get("gap", {})) for p in probes.values()]
    gaps = [(n, g) for n, g in gaps if g]
    if gaps:
        lines += [
            "**Look-ahead probe (AUC)**: DiD = (pre orig - pre anon) - (post orig - post anon); "
            "> 0 suggests recall of pre-cutoff outcomes.",
            "",
            "| model | pre orig | pre anon | post orig | post anon | pre - post (orig) | DiD |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {n} | {_ci(g['auc'], 'pre_orig')} | {_ci(g['auc'], 'pre_anon')} | {_ci(g['auc'], 'post_orig')} | "
            f"{_ci(g['auc'], 'post_anon')} | {_ci(g['auc'], 'pre_minus_post_orig')} | {_ci(g['auc'], 'did')} |"
            for n, g in gaps
        ]
        lines.append("")
    lines += scaling_md(cfg)
    lines += posttrain_md(cfg)

    ports = [(n, m["portfolio"]) for n, m in _method_rows(baselines, probes) if "portfolio" in m]
    if ports:
        lines += [
            "**Long-short on post-cutoff test** (top vs bottom tercile of score, cut-offs from val, "
            f"{ports[0][1]['cost_bps_one_way']:.0f} bps per side, market-hedged)",
            "",
            "| method | positions | active days | ann. return | ann. vol | Sharpe [95% CI] |",
            "|---|---:|---:|---:|---:|---|",
        ]
        lines += [
            f"| {n} | {p['n_positions']} | {p.get('n_active_days', 0)} | {_f(p.get('ann_return'))} | "
            f"{_f(p.get('ann_vol'))} | {_ci(p, 'sharpe', 2)} |"
            for n, p in ports
        ]
        lines.append("")
        missing = [n for n, m in _method_rows(baselines, probes) if "portfolio" not in m]
        if missing:
            lines += [
                f"No portfolio for {', '.join(missing)}: the rule needs two distinct validation tercile cut-offs "
                "(scores that are mostly tied have none) and prices for the test period.",
                "",
            ]
    return "\n".join(lines)


def _scaling(cfg: DataConfig) -> dict | None:
    path = cfg.run_results_dir / SCALING_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def scaling_md(cfg: DataConfig) -> list[str]:
    sc = _scaling(cfg)
    if not sc:
        return []
    out = [
        f"**Memorization vs. model size** (exploratory, not pre-registered): one joint bootstrap over the "
        f"{sc['n_models']} zero-shot models, which all score the same {sc['n_pre']} + {sc['n_post']} filings.",
        "",
        "| quantity | estimate [95% CI] |",
        "|---|---|",
        f"| mean DiD over models | {_ci(sc, 'mean_did')} |",
    ]
    if "slope_per_decade" in sc:
        out += [
            f"| slope of DiD per 10x parameters | {_ci(sc, 'slope_per_decade')} |",
            f"| ... from the masking effect before the cutoff | {_ci(sc, 'slope_anon_effect_pre')} |",
            f"| ... minus the masking effect after the cutoff | {_ci(sc, 'slope_anon_effect_post')} |",
        ]
    if sc.get("loo"):
        out += [
            "",
            f"Leave one model out: the slope interval excludes 0 in {sc['loo_n_excluding_zero']} of "
            f"{len(sc['loo'])} cases.",
            "",
            "| model left out | slope per 10x [95% CI] |",
            "|---|---|",
            *(f"| {r['dropped']} | {_ci(r, 'slope')} |" for r in sc["loo"]),
        ]
    return [*out, ""]


def _comparisons(cfg: DataConfig) -> list[dict]:
    path = cfg.run_results_dir / COMPARE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def posttrain_md(cfg: DataConfig) -> list[str]:
    root = cfg.run_results_dir
    trained = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "methods").glob("*.json"))]
    if not trained:
        return []
    out = [
        "**Post-trained students: faithfulness of the generated reasoning** (val + post-cutoff test)",
        "",
        "| run | parse failures | cites numbers | fact precision | leak rate |",
        "|---|---:|---:|---:|---:|",
        *(
            f"| {t['run']} | {_f(t.get('parse_failure_rate'))} | {_f(t.get('cites_numbers_rate'))} | "
            f"{_f(t.get('fact_precision_mean'))} | {_f(t.get('leak_rate'))} |"
            for t in trained
        ),
        "",
    ]
    comps = _comparisons(cfg)
    if comps:
        out += [
            "**Paired comparisons on the post-cutoff test**: A - B on the same filings, "
            "[95% paired bootstrap CI]; methods with several seeds enter as their seed average. "
            "Pre-registered, except the rows marked (expl.), added after the results were seen. "
            "Lower Brier and ECE are better.",
            "",
            "| comparison | n | A runs | ΔAUC | ΔBrier | ΔECE |",
            "|---|---:|---:|---|---|---|",
            *(
                f"| {c['question']} | {c['n']} | {len(c['a'])} | {_ci(c, 'auc_diff')} | "
                f"{_ci(c, 'brier_diff')} | {_ci(c, 'ece_diff')} |"
                for c in comps
            ),
            "",
        ]
    return out


def summary_macros(
    baselines: dict, probes: dict[str, dict], scaling: dict | None, comparisons: list[dict] | None = None
) -> dict[str, str]:
    """Aggregates the paper's text refers to, so that its sentences stay true when models are added."""
    from nopeeking.eval.latex import num, tex

    zero_shot = [p for p in probes.values() if not p.get("adapter") and p.get("gap")]
    out = {"Probe N Models": str(len(zero_shot))}
    tfidf = baselines.get("methods", {}).get("tfidf_lr", {}).get("test_post", {})
    posts = [(p["model"], p["metrics"]["original"]["test_post"]) for p in zero_shot]
    if posts:
        name, best = max(posts, key=lambda r: r[1]["auc"])
        out |= {
            "Best LLM": tex(name.split("/")[-1]),
            "Best LLM test post auc": num(best["auc"]),
            "Best LLM test post auc lo": num(best["auc_lo"]),
            "Best LLM test post auc hi": num(best["auc_hi"]),
            "N LLM did above zero": str(sum(p["gap"]["auc"]["did_lo"] > 0 for p in zero_shot)),
            # resolution of the probe: half-width of a single model's 95% DiD interval
            "Did halfwidth mean": num(
                sum((p["gap"]["auc"]["did_hi"] - p["gap"]["auc"]["did_lo"]) / 2 for p in zero_shot)
                / len(zero_shot)
            ),
        }
        if tfidf:
            out["N LLM above tfidf"] = str(sum(m["auc"] > tfidf["auc"] for _, m in posts))
        # answer mass P(Yes) + P(No): how far each model follows the answer format; the lowest, and the next one
        masses = sorted((p["answer_mass_mean"], p["model"]) for p in zero_shot if p.get("answer_mass_mean"))
        if masses:
            out["Answer mass min"] = num(masses[0][0])
            out["Answer mass min model"] = tex(masses[0][1].split("/")[-1])
        if len(masses) > 1:
            out["Answer mass second min"] = num(masses[1][0])
    for k, v in (scaling or {}).items():
        if isinstance(v, float):
            out[f"Scaling {k}"] = num(v)
        elif k == "n_models":
            out["Scaling N Models"] = str(v)
        elif k == "loo":
            out["Scaling loo N"] = str(len(v))
            out["Scaling loo n excluding zero"] = str(scaling["loo_n_excluding_zero"])
            # the model whose removal moves the slope most
            top = max(v, key=lambda r: abs(r["slope"] - scaling["slope_per_decade"]))
            out["Scaling loo top model"] = tex(top["dropped"].split("/")[-1])
            for suffix in ("", "_lo", "_hi"):
                out[f"Scaling loo top slope{suffix.replace('_', ' ')}"] = num(top[f"slope{suffix}"])
    for c in comparisons or []:
        out[f"Cmp {c['key']} n"] = f"{c['n']:,}"
        out[f"Cmp {c['key']} n seeds"] = str(len(c["a"]))
        for k in ("auc", "brier", "ece"):
            for suffix in ("diff", "diff_lo", "diff_hi"):
                out[f"Cmp {c['key']} {k} {suffix}"] = num(c[f"{k}_{suffix}"])
            out[f"Cmp {c['key']} a {k}"] = num(c[f"a_{k}"])
            out[f"Cmp {c['key']} b {k}"] = num(c[f"b_{k}"])
    return out


def rationale_macros(cfg: DataConfig) -> dict[str, str]:
    """Teacher-rationale counts (generated, kept, rejected by reason) and the SFT arms' shared filings."""
    d = Path(cfg.dataset_dir) / "rationales"
    out: dict[str, str] = {}
    for f in sorted(d.glob("*_summary.json")) if d.is_dir() else []:
        s = json.loads(f.read_text(encoding="utf-8"))
        v = s["variant"]
        out[f"Rationale {v} n"] = f"{s['n']:,}"
        out[f"Rationale {v} kept"] = f"{s['kept']:,}"
        for reason, n in s.get("reject_reasons", {}).items():
            if reason:
                out[f"Rationale {v} reject {reason}"] = f"{n:,}"
    if (d / "hindsight.parquet").exists() and (d / "control.parquet").exists():
        import pandas as pd

        from nopeeking.eval.latex import num
        from nopeeking.prompts import parse_answer
        from nopeeking.train.rationales import kept_ids

        shared = kept_ids(cfg, ["hindsight", "control"])
        out["SFT Shared Filings"] = f"{len(shared):,}"
        # stated confidence |p - 0.5| of the rationales the SFT arms train on (descriptive, not pre-registered)
        for v in ("hindsight", "control"):
            r = pd.read_parquet(d / f"{v}.parquet", columns=["id", "completion"])
            p = r[r["id"].isin(shared)]["completion"].map(lambda c: parse_answer(c).get("p_up")).astype(float)
            out[f"Rationale {v} confidence"] = num((p - 0.5).abs().mean())
    return out


def confidence_macros(cfg: DataConfig) -> dict[str, str]:
    """Mean stated confidence |p - 0.5| of each post-trained method on the post-cutoff test, averaged over seeds
    (descriptive, not pre-registered): do students trained on hindsight rationales state more extreme odds?"""
    import re

    import pandas as pd

    from nopeeking.eval.latex import num

    root = cfg.run_results_dir / "predictions"
    paths = sorted(root.glob("adapter__*.parquet")) if root.is_dir() else []
    if not paths:
        return {}
    split = pd.read_parquet(cfg.dataset_path, columns=["id", "split"]).set_index("id")["split"]
    per_method: dict[str, list[float]] = {}
    for path in paths:
        run = path.stem.removeprefix("adapter__")
        method = re.sub(r"-s\d+$", "", run).partition("-")[0]
        p = pd.read_parquet(path)
        p = p[p["id"].map(split) == "test_post"]["p_up"].astype(float)
        per_method.setdefault(method, []).append(float((p - 0.5).abs().mean()))
    return {f"Post {m} confidence": num(sum(v) / len(v)) for m, v in per_method.items()}


def compute_macros(cfg: DataConfig) -> dict[str, str]:
    """Compute statement, from ``compute.json`` (written by ``scripts/compute_usage.py``)."""
    path = cfg.run_results_dir / "compute.json"
    if not path.exists():
        return {}
    c = json.loads(path.read_text(encoding="utf-8"))
    return {
        "Compute cpu runner hours": f"{c['cpu']['runner_hours']:.0f}",
        "Compute cpu jobs": str(c["cpu"]["jobs"]),
        "Compute gpu wall hours": f"{c['gpu']['wall_hours']:.1f}",
        "Compute gpu jobs": str(len(c["gpu"]["jobs"])),
    }


def scaling_figure(cfg: DataConfig, path: Path) -> Path | None:
    """DiD against parameter count (log scale), one colour per family, with the TF-IDF control as a band."""
    sc = _scaling(cfg)
    if not sc:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    _, baselines, _, _ = _load(cfg)
    families = sorted({m["family"] for m in sc["models"]})
    palette = [BLUE, ORANGE, "#1f9d6b", "#8a5cd1", "#c0398b", INK2]
    color = {f: palette[i % len(palette)] for i, f in enumerate(families)}
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ctrl = baselines.get("tfidf_lr_gap", {}).get("auc")
    if ctrl:
        ax.axhspan(ctrl["did_lo"], ctrl["did_hi"], color=GRID, lw=0, label="TF-IDF control (95% CI)")
    ax.axhline(0, color=AXIS, lw=1, ls="--")
    for k, fam in enumerate(families):
        pts = sorted((m for m in sc["models"] if m["family"] == fam), key=lambda m: m["params_b"])
        dodge = 1 + 0.035 * (k - (len(families) - 1) / 2)  # families of equal size side by side, not on top
        xs = np.array([m["params_b"] for m in pts]) * dodge
        ys = np.array([m["did"] for m in pts])
        err = np.array([[m["did"] - m["did_lo"] for m in pts], [m["did_hi"] - m["did"] for m in pts]])
        ax.errorbar(
            xs, ys, yerr=err, fmt="o-", color=color[fam], ms=7, lw=1.5, capsize=0, mec=SURFACE, label=fam
        )
    ax.set_xscale("log")
    # octave ticks: one label per model would collide where several models share a size (7-8B)
    sizes = [m["params_b"] for m in sc["models"]]
    ticks = [t for t in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64) if min(sizes) / 1.5 <= t <= max(sizes) * 1.5]
    ax.set_xticks(ticks, [f"{t:g}B" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Parameters (log scale)", color=INK2)
    ax.set_ylabel("DiD of AUC (> 0: recall)", color=INK2)
    if "slope_per_decade" in sc:
        ax.set_title(
            f"Slope per 10x parameters: {sc['slope_per_decade']:+.3f} "
            f"[{sc['slope_per_decade_lo']:+.3f}, {sc['slope_per_decade_hi']:+.3f}]",
            loc="left",
            color=INK,
            fontsize=10,
        )
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def hero_figure(cfg: DataConfig, path: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, baselines, probes, _ = _load(cfg)
    entries = []
    if baselines.get("tfidf_lr_gap"):
        entries.append(("TF-IDF + LR\n(control)", baselines["tfidf_lr_gap"]["auc"]))
    entries += [(p["model"].split("/")[-1], p["gap"]["auc"]) for p in probes.values() if p.get("gap")]
    if not entries:
        return None
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
        }
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 0.7 * len(entries) + 1.8), sharey=True, sharex=True, facecolor=SURFACE
    )
    for ax, variant, title in ((axes[0], "orig", "Original text"), (axes[1], "anon", "Anonymized text")):
        ax.set_facecolor(SURFACE)
        for i, (_, g) in enumerate(entries):
            for dy, key, color, label in (
                (-0.15, "pre", BLUE, "Before cutoff (2023)"),
                (0.15, "post", ORANGE, "After cutoff (2025-07+)"),
            ):
                k = f"{key}_{variant}"
                v, lo, hi = g[k], g[f"{k}_lo"], g[f"{k}_hi"]
                ax.plot([lo, hi], [i + dy, i + dy], color=color, lw=2, solid_capstyle="round")
                ax.plot(
                    v, i + dy, "o", ms=8, color=color, mec=SURFACE, mew=2, label=label if i == 0 else None
                )
        ax.axvline(0.5, color=AXIS, lw=1, ls="--")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel("AUC, 95% bootstrap CI (0.5 = chance)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(entries)), [e[0] for e in entries], color=INK2)
    axes[0].set_ylim(len(entries) - 0.5, -0.5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        f"Does skill vanish after the training cutoff? ({cfg.name} set)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=12,
        y=1.0,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    try:  # vector copy for the paper; the PNG is enough if the PDF backend cannot load
        fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE, bbox_inches="tight")
    except Exception as err:
        import logging

        logging.getLogger(__name__).warning("hero.pdf not written (%r); the paper uses hero.png", err)
    plt.close(fig)
    return path


def build_report(cfg: DataConfig, readme: Path | None = None) -> list[Path]:
    from nopeeking.eval.scaling import scaling_analysis

    root = cfg.run_results_dir
    root.mkdir(parents=True, exist_ok=True)
    _, _, probes0, _ = _load(cfg)
    scaling = scaling_analysis(cfg, probes0, _model_meta(), seed=cfg.seed)
    if scaling:
        (root / SCALING_FILE).write_text(json.dumps(scaling, indent=2), encoding="utf-8")
    from nopeeking.eval.compare import compare_methods

    comparisons = compare_methods(cfg, seed=cfg.seed)
    (root / COMPARE_FILE).unlink(missing_ok=True)
    if comparisons:
        (root / COMPARE_FILE).write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    summary = markdown_summary(cfg)
    written = []
    (root / "summary.md").write_text(summary, encoding="utf-8")
    written.append(root / "summary.md")
    from nopeeking.eval.latex import write_latex

    stats, baselines, probes, flog = _load(cfg)
    gaps = (
        [("TF-IDF + LR (control)", baselines["tfidf_lr_gap"]["auc"])] if baselines.get("tfidf_lr_gap") else []
    )
    gaps += [(p["model"], p["gap"]["auc"]) for p in probes.values() if p.get("gap")]
    trained = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "methods").glob("*.json"))]
    written += write_latex(
        cfg,
        _method_rows(baselines, probes),
        gaps,
        trained,
        stats,
        flog,
        summary_macros(baselines, probes, scaling, comparisons)
        | rationale_macros(cfg)
        | confidence_macros(cfg)
        | compute_macros(cfg),
        comparisons,
    )
    for fig in (
        hero_figure(cfg, root / "figures" / "hero.png"),
        scaling_figure(cfg, root / "figures" / "scaling.png"),
    ):
        if fig:
            written.append(fig)
    if readme and readme.exists():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            block = f"{START}\n<!-- generated by `nopeeking report --config ...`; do not edit -->\n\n{summary}\n{END}"
            readme.write_text(head + block + tail, encoding="utf-8")
            written.append(readme)
    return written
