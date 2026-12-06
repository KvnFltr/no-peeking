"""Evaluate a trained adapter on val + post-cutoff test.

Direct-label adapters are scored with one forward pass (P(Yes)); reasoning adapters generate an answer that is
parsed. Unparsable answers get p = 0.5 and are counted, so format failures cost accuracy instead of vanishing.
Generated reasoning is also scored for fact precision and leakage (faithfulness).

Predictions (and generations) are saved before any metric is computed, and ``cached=True`` recomputes the
metrics from them without loading a model: the GPU part can run on a remote machine that cannot download
prices, and the market metrics are filled in locally afterwards.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from nopeeking.train.common import load_run, prompt_chars

log = logging.getLogger(__name__)


def _score_direct(run: dict, cfg, df: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    from nopeeking.eval.llm import YesNoScorer
    from nopeeking.prompts import direct_messages

    scorer = YesNoScorer(
        run["base_model"],
        adapter=run["output_dir"],
        init_adapter=run.get("init_adapter"),
        max_input_tokens=run.get("max_prompt_tokens", 1024),
    )
    h = cfg.horizon
    ids = [
        scorer.render(
            direct_messages(r, max_chars=prompt_chars(scorer.tok, r, run, h, direct=True), horizon=h)
        )
        for _, r in df.iterrows()
    ]
    p, _ = scorer.score(ids, batch_size=batch_size)
    return pd.DataFrame({"id": df["id"], "p_up": p})


def _generate(run: dict, cfg, df: pd.DataFrame, batch_size: int) -> pd.DataFrame:
    import torch

    from nopeeking.eval.llm import chat_text, load_model
    from nopeeking.prompts import parse_answer, reasoning_messages
    from nopeeking.train.rewards import fact_precision, leak_flags

    # an adapter trained from another one (DPO, GRPO) is evaluated on the weights it was trained on
    tok, model, _ = load_model(
        run["base_model"], adapter=run["output_dir"], init_adapter=run.get("init_adapter")
    )
    tok.padding_side = "left"
    h = cfg.horizon
    rows_out = []
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size]
        prompts = [
            chat_text(tok, reasoning_messages(r, max_chars=prompt_chars(tok, r, run, h), horizon=h))
            for _, r in batch.iterrows()
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=run.get("max_new_tokens", 320),
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for (_, r), text in zip(batch.iterrows(), texts, strict=True):
            parsed = parse_answer(text)
            rows_out.append(
                {
                    "id": r["id"],
                    "p_up": parsed["p_up"],
                    "completion": text,
                    "fact_precision": fact_precision(str(parsed["reasoning"]), str(r["text"])),
                    "leak": bool(leak_flags(text)),
                }
            )
        if (i // batch_size) % 25 == 0:
            log.info("%s: %d/%d generated", Path(run["output_dir"]).name, len(rows_out), len(df))
    return pd.DataFrame(rows_out)


def evaluate_adapter(
    config_path: str,
    splits: tuple[str, ...] = ("val", "test_post"),
    batch_size: int = 8,
    seed: int | None = None,
    cached: bool = False,
) -> str:
    from nopeeking.eval.evaluate import evaluate, load_market

    run, cfg = load_run(config_path, seed)
    df = pd.read_parquet(cfg.dataset_path)
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    name = Path(run["output_dir"]).name
    reasoning = run.get("data") != "direct_label"
    pred_path = cfg.run_results_dir / "predictions" / f"adapter__{name}.parquet"
    gen_path = cfg.run_results_dir / "generations" / f"{name}.parquet"
    if not cached:
        if reasoning:
            gen = _generate(run, cfg, df, batch_size)
            gen_path.parent.mkdir(parents=True, exist_ok=True)
            gen.to_parquet(gen_path, index=False)
            preds = gen[["id"]].assign(p_up=gen["p_up"].astype(float).fillna(0.5))
        else:
            preds = _score_direct(run, cfg, df, batch_size)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(pred_path, index=False)

    preds = pd.read_parquet(pred_path)
    missing = set(df["id"]) - set(preds["id"])
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(df)} filings missing from {pred_path}")
    preds = preds[preds["id"].isin(df["id"])]
    extra: dict = {}
    if reasoning:
        gen = pd.read_parquet(gen_path)
        gen = gen[gen["id"].isin(df["id"])]
        fp = gen["fact_precision"].astype(float)
        extra = {
            "parse_failure_rate": float(gen["p_up"].isna().mean()),
            "fact_precision_mean": float(fp.mean()) if fp.notna().any() else None,
            "cites_numbers_rate": float(fp.notna().mean()),
            "leak_rate": float(gen["leak"].mean()),
        }
    try:
        market = load_market(cfg, df)
    except Exception as err:  # e.g. Yahoo blocking a cloud IP: rerun with cached=True where prices load
        log.warning("prices unavailable, long-short portfolio skipped: %r", err)
        market = None
    card = (
        Path(run["output_dir"]) / "run_config.json"
    )  # written by training: size of the data, wall-clock time
    if card.exists():
        c = json.loads(card.read_text(encoding="utf-8"))
        n_train = c.get("n_examples", c.get("n_pairs", c.get("n_prompts")))
        extra |= {"n_train": n_train, "train_runtime_s": c.get("train_metrics", {}).get("train_runtime")}
    result = {
        "run": name,
        "config": run["_path"],
        "seed": run["train"].get("seed", 0),
        "n_eval": len(preds),
        **extra,
        "metrics": evaluate(preds, df, cfg, market),
        "p_up_std": float(np.std(preds["p_up"])),
    }
    out = cfg.run_results_dir / "methods"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return str(path)
