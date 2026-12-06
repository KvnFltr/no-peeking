"""Supervised fine-tuning with LoRA. ``data``: ``direct_label`` (answer Yes/No) or ``rationales`` (a teacher variant)."""

from __future__ import annotations

import logging

from nopeeking.prompts import direct_messages, reasoning_messages
from nopeeking.train.common import (
    filter_kwargs,
    load_policy,
    load_run,
    load_tokenizer,
    lora_config,
    prompt_chars,
    save_run_card,
    train_rows,
    trainer_args,
)

log = logging.getLogger(__name__)


def build_examples(run: dict, cfg, tok) -> list[dict]:
    """``same_filings_as: [variants]`` restricts training to the filings whose rationales were kept for all of
    those variants, so that the SFT arms differ only in their targets, not in which filings or how many."""
    from nopeeking.train.rationales import kept_ids, load_kept

    rows = train_rows(cfg).set_index("id", drop=False)
    if run.get("same_filings_as"):
        rows = rows[rows.index.isin(kept_ids(cfg, run["same_filings_as"]))]
    h = cfg.horizon
    if run["data"] == "direct_label":
        return [
            {
                "prompt": direct_messages(r, max_chars=prompt_chars(tok, r, run, h, direct=True), horizon=h),
                "completion": [{"role": "assistant", "content": "Yes" if r["y_up"] else "No"}],
            }
            for _, r in rows.iterrows()
        ]
    kept = load_kept(cfg, run["rationale_variant"])
    kept = kept[kept["id"].isin(rows.index)]
    out = []
    for _, k in kept.iterrows():
        r = rows.loc[k["id"]]
        chars = int(k["prompt_chars"]) if "prompt_chars" in k else prompt_chars(tok, r, run, h)
        out.append(
            {
                "prompt": reasoning_messages(r, max_chars=chars, horizon=h),
                "completion": [{"role": "assistant", "content": k["completion"]}],
            }
        )
    return out


def train(config_path: str, seed: int | None = None) -> str:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    run, cfg = load_run(config_path, seed)
    tok = load_tokenizer(run["base_model"])
    examples = build_examples(run, cfg, tok)
    log.info("SFT %s: %d examples", run["output_dir"], len(examples))
    args = SFTConfig(
        **filter_kwargs(
            SFTConfig,
            {**trainer_args(run), "max_length": run.get("max_length", 1536), "completion_only_loss": True},
        )
    )
    trainer = SFTTrainer(
        model=load_policy(run),
        args=args,
        train_dataset=Dataset.from_list(examples),
        processing_class=tok,
        peft_config=lora_config(run),
    )
    result = trainer.train()
    trainer.save_model(run["output_dir"])
    save_run_card(run, run["output_dir"], {"n_examples": len(examples), "train_metrics": result.metrics})
    return run["output_dir"]
