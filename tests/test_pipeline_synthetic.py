"""End-to-end baselines + report on a synthetic dataset (no network: prices come from a pre-filled cache)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nopeeking.config import DataConfig
from nopeeking.eval.baselines import run_baselines
from nopeeking.eval.report import END, START, build_report

GOOD = "record revenue raised guidance strong demand margin expansion"
BAD = "impairment charge lowered outlook weak demand restructuring"


def _make(tmp_path):
    rng = np.random.default_rng(0)
    cal = pd.bdate_range("2018-01-01", "2026-06-30")
    tickers = [f"T{i}" for i in range(8)]
    cache = tmp_path / "cache" / "prices"
    cache.mkdir(parents=True)
    for t in [*tickers, "SPY"]:
        px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(cal))))
        pd.DataFrame({"close": px}, index=cal).to_parquet(cache / f"{t}.parquet")
    rows = []
    windows = {
        "train": ("2018-01-01", "2022-12-31", 160),
        "test_pre": ("2023-01-01", "2023-12-31", 60),
        "val": ("2024-01-01", "2024-12-31", 40),
        "test_post": ("2025-07-01", "2026-06-01", 60),
    }
    for split, (lo, hi, n) in windows.items():
        days = rng.choice(pd.bdate_range(lo, hi), n)
        for k, d in enumerate(days):
            up = int(rng.random() < 0.5)
            words = (GOOD if up else BAD) if rng.random() < 0.8 else (BAD if up else GOOD)
            t = tickers[k % len(tickers)]
            rows.append(
                {
                    "id": f"{split}-{k}",
                    "split": split,
                    "ticker": t,
                    "cik": 1000 + k % 8,
                    "company": f"Company {t} Inc.",
                    "aliases": json.dumps([f"Company {t} Inc."]),
                    "tickers_all": json.dumps([t]),
                    "event_day": pd.Timestamp(d),
                    "filing_date": pd.Timestamp(d),
                    "items": "2.02",
                    "event_type": "earnings",
                    "text": f"Company {t} Inc. reported {words}.",
                    "y_up": up,
                    "ar_3d_w": (0.02 if up else -0.02) + rng.normal(0, 0.01),
                }
            )
    cfg = DataConfig(
        name="synthetic",
        start="2018-01-01",
        end="2026-06-30",
        cache_dir=str(tmp_path / "cache"),
        out_dir=str(tmp_path / "processed"),
        results_dir=str(tmp_path / "results"),
    )
    cfg.dataset_dir.mkdir(parents=True)
    df = pd.DataFrame(rows)
    df.to_parquet(cfg.dataset_path)
    stats = {
        "n": len(df),
        "first_filing": "2018-01-02",
        "last_filing": "2026-06-01",
        "splits": df["split"].value_counts().to_dict(),
        "up_rate_by_split": df.groupby("split")["y_up"].mean().to_dict(),
    }
    (cfg.dataset_dir / "stats.json").write_text(json.dumps(stats))
    (cfg.dataset_dir / "filter_log.json").write_text(
        json.dumps([{"step": "synthetic", "n_before": None, "n_after": len(df), "note": ""}])
    )
    return cfg


def test_baselines_and_report(tmp_path):
    cfg = _make(tmp_path)
    res = json.loads(Path(run_baselines(cfg)).read_text(encoding="utf-8"))
    tfidf = res["methods"]["tfidf_lr"]["test_post"]
    assert tfidf["auc"] > 0.7  # words carry signal by construction
    assert res["methods"]["majority"]["test_post"]["auc"] == 0.5
    assert "portfolio" in res["methods"]["tfidf_lr"]
    assert "did" in res["tfidf_lr_gap"]["auc"]

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{START}\nold\n{END}\noutro\n", encoding="utf-8")
    written = build_report(cfg, readme=readme)
    text = readme.read_text(encoding="utf-8")
    assert "old" not in text and "tfidf_lr" in text and text.endswith("outro\n")
    assert any(str(p).endswith("hero.png") for p in written)
    assert "\\newcommand" in (cfg.run_results_dir / "macros.tex").read_text(encoding="utf-8")


class _FakeScorer:
    """Stands in for the language model: scores the filing text, so no download or GPU is needed."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, build):
        msgs = build(4000)
        return msgs[-1]["content"]

    def score(self, texts, batch_size=4):
        p = np.array([0.7 if "record revenue" in t else 0.3 for t in texts])
        return p, np.ones(len(texts))


def test_probe_shards_merge_to_the_unsharded_result(tmp_path, monkeypatch):
    import nopeeking.eval.llm as llm
    from nopeeking.eval.probe import run_probe

    monkeypatch.setattr(llm, "YesNoScorer", _FakeScorer)
    cfg = _make(tmp_path)
    pred = cfg.run_results_dir / "predictions" / "probe__fake__512.parquet"
    parts = []
    for i in range(3):
        assert run_probe(cfg, "fake", max_input_tokens=512, with_market=False, shard=(i, 3)) == str(pred)
        parts.append(pd.read_parquet(pred))
        pred.unlink()
    merged = pd.concat(parts, ignore_index=True)
    n_jobs = 60 + 60 + 40 + 60 + 60  # original for 3 splits + anonymized for the 2 probe splits
    assert len(merged) == n_jobs and not merged.duplicated(["id", "variant"]).any()

    merged.to_parquet(pred, index=False)
    sharded = json.loads(Path(run_probe(cfg, "fake", max_input_tokens=512, with_market=False)).read_text())
    pred.unlink()
    direct = json.loads(Path(run_probe(cfg, "fake", max_input_tokens=512, with_market=False)).read_text())
    assert sharded["gap"]["auc"]["did"] == direct["gap"]["auc"]["did"]
    assert sharded["metrics"]["original"]["test_post"]["auc"] > 0.6


def test_probe_cached_only_refuses_to_load_a_model(tmp_path):
    import pytest

    from nopeeking.eval.probe import run_probe

    cfg = _make(tmp_path)
    with pytest.raises(RuntimeError, match="missing"):
        run_probe(cfg, "fake", max_input_tokens=512, with_market=False, cached_only=True)


def test_scaling_joint_bootstrap_matches_per_model_did(tmp_path, monkeypatch):
    import nopeeking.eval.llm as llm
    from nopeeking.eval.probe import run_probe
    from nopeeking.eval.report import summary_macros
    from nopeeking.eval.scaling import scaling_analysis

    monkeypatch.setattr(llm, "YesNoScorer", _FakeScorer)
    cfg = _make(tmp_path)
    meta = {f"fake/m{i}": {"params_b": size, "family": "Fake"} for i, size in enumerate((0.5, 1.5, 3.0, 7.0))}
    probes = {}
    for name in meta:
        path = Path(run_probe(cfg, name, max_input_tokens=512, with_market=False))
        probes[path.stem] = json.loads(path.read_text())
    sc = scaling_analysis(cfg, probes, meta, n_boot=200)
    assert sc["n_models"] == 4 and sc["n_pre"] == 60 and sc["n_post"] == 60
    for m in sc["models"]:
        assert abs(m["did"] - probes[m["model"].replace("/", "__")]["gap"]["auc"]["did"]) < 1e-12
    # identical predictions for every size: the DiD cannot depend on size, in any bootstrap draw
    assert sc["slope_per_decade"] == 0 and sc["slope_per_decade_lo"] == 0 and sc["slope_per_decade_hi"] == 0
    macros = summary_macros({}, probes, sc)
    assert macros["Probe N Models"] == "4" and macros["Scaling N Models"] == "4"
    # leave-one-out: every slope is 0 here, so the "most influential" model is any of them, with slope 0
    assert macros["Scaling loo N"] == "4" and macros["Scaling loo top slope"] == "0.000"
    assert macros["Scaling loo top model"] in {"m0", "m1", "m2", "m3"}


def test_compute_macros_read_the_compute_record(tmp_path):
    from nopeeking.eval.report import compute_macros

    cfg = _make(tmp_path)
    assert compute_macros(cfg) == {}
    cfg.run_results_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "cpu": {"runs": 2, "jobs": 5, "runner_hours": 12.4},
        "gpu": {"jobs": {"a": 1.25, "b": 0.5}, "wall_hours": 1.75},
    }
    (cfg.run_results_dir / "compute.json").write_text(json.dumps(record))
    m = compute_macros(cfg)
    assert m == {
        "Compute cpu runner hours": "12",
        "Compute cpu jobs": "5",
        "Compute gpu wall hours": "1.8",
        "Compute gpu jobs": "2",
    }


class _CharTok:
    """Four characters per token, no chat template (``chat_text`` then joins the messages)."""

    chat_template = None

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text) // 4 + 1))


def test_prompts_are_sized_to_the_token_budget_not_cut(tmp_path):
    from nopeeking.eval.llm import chat_text, fit_chars
    from nopeeking.prompts import reasoning_messages
    from nopeeking.train.common import prompt_chars

    cfg = _make(tmp_path)
    row = pd.read_parquet(cfg.dataset_path).iloc[0].to_dict()
    row["text"] = "Revenue rose 12% to $4.1 billion. " * 400  # ~13,600 characters
    tok = _CharTok()
    n_tokens = lambda c: len(tok.encode(chat_text(tok, reasoning_messages(row, max_chars=c))))  # noqa: E731
    chars = fit_chars(tok, lambda c: reasoning_messages(row, max_chars=c), max_tokens=900, max_chars=6000)
    assert n_tokens(chars) <= 900 < n_tokens(6000)
    assert n_tokens(chars) > 800  # shrinks to the budget, not far below it
    msgs = reasoning_messages(row, max_chars=chars)
    assert msgs[-1]["content"].rstrip().endswith(reasoning_messages(row)[-1]["content"].rstrip()[-40:])
    assert prompt_chars(tok, row, {"max_prompt_tokens": 900, "max_chars": 6000}, horizon=3) == chars
    assert prompt_chars(tok, row, {"max_prompt_tokens": 10_000, "max_chars": 6000}, horizon=3) == 6000


def test_sft_arms_train_on_the_same_filings(tmp_path):
    from nopeeking.train.sft import build_examples

    cfg = _make(tmp_path)
    train = pd.read_parquet(cfg.dataset_path).query("split == 'train'")
    ids = train["id"].tolist()
    (cfg.dataset_dir / "rationales").mkdir()
    for variant, kept in (("hindsight", ids[:120]), ("control", ids[40:])):  # both kept: ids[40:120]
        pd.DataFrame(
            {
                "id": ids,
                "kept": [i in kept for i in ids],
                "completion": [f"{variant} rationale for {i}" for i in ids],
                "prompt_chars": 6000,
            }
        ).to_parquet(cfg.dataset_dir / "rationales" / f"{variant}.parquet")
    common = set(ids[40:120])
    base = {"max_prompt_tokens": 1024, "max_chars": 6000, "same_filings_as": ["hindsight", "control"]}
    arms = {
        "direct": {**base, "data": "direct_label"},
        "hindsight": {**base, "data": "rationales", "rationale_variant": "hindsight"},
        "control": {**base, "data": "rationales", "rationale_variant": "control"},
    }
    ex = {k: build_examples(run, cfg, _CharTok()) for k, run in arms.items()}
    assert {len(v) for v in ex.values()} == {len(common)}
    for v in ("hindsight", "control"):
        assert {e["completion"][0]["content"] for e in ex[v]} == {f"{v} rationale for {i}" for i in common}
    n_up = int(train.set_index("id").loc[sorted(common), "y_up"].sum())
    assert sum(e["completion"][0]["content"] == "Yes" for e in ex["direct"]) == n_up
    # without the restriction each arm keeps its own filings
    solo = build_examples(
        {k: v for k, v in arms["hindsight"].items() if k != "same_filings_as"}, cfg, _CharTok()
    )
    assert len(solo) == 120


def test_posttrain_table_has_one_row_per_method_with_the_seed_range():
    from nopeeking.eval.latex import group_runs, posttrain_table

    def run(name, auc, runtime=None):
        out = {"run": name, "metrics": {"test_post": {"auc": auc, "brier": 0.25, "ece": 0.02}}}
        return out | ({"train_runtime_s": runtime} if runtime else {})

    trained = [
        run("sft_hindsight-qwen0.5b", 0.52, 600),
        run("sft_hindsight-qwen0.5b-s1", 0.54, 660),
        run("sft_hindsight-qwen0.5b-s2", 0.50, 540),
        run("sft_direct-qwen0.5b", 0.53),
    ]
    groups = group_runs(trained)
    assert list(groups) == ["sft_direct-qwen0.5b", "sft_hindsight-qwen0.5b"]  # table order, not file order
    rows = [line for line in posttrain_table(trained).splitlines() if line.startswith("SFT")]
    assert len(rows) == 2
    hind = rows[1].split(" & ")
    assert hind[1] == "3" and hind[2].startswith("0.520") and "[0.500, 0.540]" in hind[2]
    assert hind[-1].startswith("10")  # mean training time in minutes
    assert rows[0].split(" & ")[2] == "0.530"  # a single seed has no range


def test_warmup_is_a_fraction_of_the_steps_in_any_transformers():
    pytest.importorskip("transformers")
    from transformers import TrainingArguments

    from nopeeking.train.common import warmup_kwargs

    ((key, value),) = warmup_kwargs(0.05).items()
    assert value == 0.05 and key in {f.name for f in __import__("dataclasses").fields(TrainingArguments)}


def test_load_run_seed_suffixes_the_output_dir(tmp_path):
    import yaml

    from nopeeking.train.common import load_run

    _make(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump({"name": "synthetic", "results_dir": str(tmp_path / "results")}))
    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump({"dataset_config": str(data), "output_dir": "out/x", "train": {"seed": 0}})
    )
    assert load_run(path)[0]["output_dir"] == "out/x"
    assert load_run(path, seed=0)[0]["output_dir"] == "out/x"
    run, _ = load_run(path, seed=2)
    assert run["output_dir"] == "out/x-s2" and run["train"]["seed"] == 2


def test_eval_adapter_cached_recomputes_metrics_without_a_model(tmp_path):
    import yaml

    from nopeeking.train.evaluate import evaluate_adapter

    cfg = _make(tmp_path)
    data = tmp_path / "data.yaml"
    data.write_text(
        yaml.safe_dump(
            {
                "name": "synthetic",
                "start": "2018-01-01",
                "end": "2026-06-30",
                "cache_dir": str(tmp_path / "cache"),
                "out_dir": str(tmp_path / "processed"),
                "results_dir": str(tmp_path / "results"),
            }
        )
    )
    run = tmp_path / "run.yaml"
    run.write_text(
        yaml.safe_dump(
            {
                "dataset_config": str(data),
                "base_model": "no-model",
                "data": "rationales",
                "output_dir": str(tmp_path / "out" / "sft_x"),
                "train": {"seed": 0},
            }
        )
    )
    df = pd.read_parquet(cfg.dataset_path)
    ev = df[df["split"].isin(["val", "test_post"])]
    p = np.where(ev["text"].str.contains("record revenue"), 0.7, 0.3)
    p[::10] = np.nan  # unparsable answers
    gen = pd.DataFrame({"id": ev["id"], "p_up": p, "completion": "...", "fact_precision": 1.0, "leak": False})
    for sub, frame, name in (
        ("generations", gen, "sft_x-s1.parquet"),
        ("predictions", gen[["id"]].assign(p_up=gen["p_up"].fillna(0.5)), "adapter__sft_x-s1.parquet"),
    ):
        (cfg.run_results_dir / sub).mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cfg.run_results_dir / sub / name, index=False)

    out = json.loads(Path(evaluate_adapter(str(run), seed=1, cached=True)).read_text())
    assert out["run"] == "sft_x-s1" and out["seed"] == 1 and out["n_eval"] == len(ev)
    assert out["parse_failure_rate"] == pytest.approx(np.isnan(p).mean())
    assert out["metrics"]["test_post"]["auc"] > 0.6
    assert "portfolio" in out["metrics"]


def test_row_metrics_match_the_reference_metrics():
    from nopeeking.eval.compare import _row_metrics
    from nopeeking.eval.metrics import auc, ece

    rng = np.random.default_rng(1)
    y = (rng.random((5, 300)) < 0.5).astype(float)
    p = np.clip(0.5 + 0.2 * (y - 0.5) + rng.normal(0, 0.2, y.shape), 0, 1)
    p[:, :20] = 0.5  # ties
    m = _row_metrics(y, p)
    for r in range(5):
        assert m["auc"][r] == pytest.approx(auc(y[r], p[r]))
        assert m["ece"][r] == pytest.approx(ece(y[r], p[r]))
        assert m["brier"][r] == pytest.approx(np.mean((p[r] - y[r]) ** 2))


def test_paired_comparisons_average_seeds_and_pair_filings(tmp_path):
    import yaml

    from nopeeking.eval.compare import compare_methods

    cfg = _make(tmp_path)
    root = cfg.run_results_dir
    df = pd.read_parquet(cfg.dataset_path)
    post = df[df["split"] == "test_post"]
    run_cfg = tmp_path / "run.yaml"
    run_cfg.write_text(yaml.safe_dump({"base_model": "fake/model"}))
    dpo_cfg = tmp_path / "dpo.yaml"
    dpo_cfg.write_text(
        yaml.safe_dump({"base_model": "fake/model", "init_adapter": "outputs/sft_hindsight-st"})
    )
    rng = np.random.default_rng(0)
    good = post["text"].str.contains("record revenue").to_numpy()
    runs = (
        ("sft_hindsight-st", 0.3, run_cfg),
        ("sft_hindsight-st-s1", 0.3, run_cfg),
        ("sft_control-st", 0.0, run_cfg),
        ("dpo-st", 0.3, dpo_cfg),
    )
    for name, signal, cfg_path in runs:
        p = np.clip(0.5 + signal * (good - 0.5) + rng.normal(0, 0.05, len(post)), 0, 1)
        for sub in ("methods", "predictions"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": post["id"], "p_up": p}).to_parquet(
            root / "predictions" / f"adapter__{name}.parquet"
        )
        metrics = {"test_post": {"auc": 0.6, "brier": 0.2, "ece": 0.05}}
        res = {"run": name, "config": str(cfg_path), "metrics": metrics}
        (root / "methods" / f"{name}.json").write_text(json.dumps(res))
    zs = post.iloc[:40]
    pd.DataFrame({"id": zs["id"], "variant": "original", "p_up": 0.5}).to_parquet(
        root / "predictions" / "probe__fake__model__512.parquet"
    )

    comps = {c["key"]: c for c in compare_methods(cfg, n_boot=200)}
    hc = comps["hindsight_vs_control"]
    assert sorted(hc["a"]) == ["sft_hindsight-st", "sft_hindsight-st-s1"] and hc["b"] == ["sft_control-st"]
    assert hc["n"] == len(post) and hc["auc_diff_lo"] > 0 and hc["brier_diff_hi"] < 0
    assert hc["auc_diff"] == pytest.approx(hc["a_auc"] - hc["b_auc"])
    assert comps["hindsight_vs_zero_shot"]["n"] == 40  # only the filings the zero-shot probe scored
    assert hc["pre_registered"] and "grpo_full_vs_sft" not in comps
    # pre-registered: DPO against the seed average; exploratory: against the one run it was trained from
    assert sorted(comps["dpo_vs_sft"]["b"]) == ["sft_hindsight-st", "sft_hindsight-st-s1"]
    start = comps["dpo_vs_start"]
    assert start["b"] == ["sft_hindsight-st"] and not start["pre_registered"]
    p_dpo = pd.read_parquet(root / "predictions" / "adapter__dpo-st.parquet")["p_up"].to_numpy()
    p_start = pd.read_parquet(root / "predictions" / "adapter__sft_hindsight-st.parquet")["p_up"].to_numpy()
    y = post["y_up"].to_numpy().astype(float)
    assert start["brier_diff"] == pytest.approx(np.mean((p_dpo - y) ** 2) - np.mean((p_start - y) ** 2))

    from nopeeking.eval.latex import compare_table

    rows = list(comps.values())
    table = compare_table(rows)
    assert table.count("\\midrule") == 2  # header, then one rule before the exploratory rows


def test_confidence_macros_average_seeds_on_the_post_cutoff_test(tmp_path):
    from nopeeking.eval.report import confidence_macros

    cfg = _make(tmp_path)
    df = pd.read_parquet(cfg.dataset_path)
    pred = cfg.run_results_dir / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    # 0.9 on post-cutoff filings, 0.5 elsewhere: only the post-cutoff test counts
    p = np.where(df["split"] == "test_post", 0.9, 0.5)
    pd.DataFrame({"id": df["id"], "p_up": p}).to_parquet(pred / "adapter__sft_x-tiny.parquet")
    pd.DataFrame({"id": df["id"], "p_up": 1 - p}).to_parquet(pred / "adapter__sft_x-tiny-s1.parquet")
    pd.DataFrame({"id": df["id"], "p_up": 0.6}).to_parquet(pred / "adapter__dpo-tiny.parquet")
    assert confidence_macros(cfg) == {"Post sft_x confidence": "0.400", "Post dpo confidence": "0.100"}


def test_hparams_table_reads_every_post_training_config():
    from nopeeking.eval.latex import POSTTRAIN_TEX, hparams_table

    body = hparams_table(Path(__file__).resolve().parents[1] / "configs" / "train")
    lines = body.splitlines()
    rows = lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]
    assert len(rows) == len(POSTTRAIN_TEX)
    assert r"4 $\times$ 4" in body and "16 pairs" in body and "1e-4" in body


def test_evaluation_merges_the_adapter_a_run_was_trained_from(tmp_path, monkeypatch):
    """DPO and GRPO train an adapter on top of the merged SFT adapter: both evaluation paths must load it too."""
    import sys
    import types

    import nopeeking.eval.llm as llm
    from nopeeking.train.evaluate import _generate, _score_direct

    seen = []

    class _Stop(Exception):
        pass

    def fake_load_model(model_id, device=None, dtype="auto", adapter=None, init_adapter=None):
        seen.append((adapter, init_adapter))
        raise _Stop

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))  # not needed before the model loads
    monkeypatch.setattr(llm, "load_model", fake_load_model)
    cfg = _make(tmp_path)
    df = pd.read_parquet(cfg.dataset_path).head(2)
    run = {"base_model": "base", "output_dir": "outputs/grpo", "init_adapter": "outputs/sft"}
    for fn in (_generate, _score_direct):
        with pytest.raises(_Stop):
            fn(run, cfg, df, batch_size=2)
    assert seen == [("outputs/grpo", "outputs/sft")] * 2
