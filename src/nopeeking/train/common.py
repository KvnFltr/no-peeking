"""Shared helpers for the training scripts: YAML run configs, LoRA, precision, TRL-version-tolerant configs."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from nopeeking.config import DataConfig, load_config

log = logging.getLogger(__name__)


def load_run(path: str | Path, seed: int | None = None) -> tuple[dict, DataConfig]:
    """Run config; ``seed`` (if it differs from the config's) re-seeds training and suffixes ``-s<seed>`` to the
    output directory, so repeated seeds of one run sit side by side."""
    run = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    run["_path"] = str(path)
    train = run.setdefault("train", {})
    if seed is not None and seed != train.get("seed", 0):
        train["seed"] = seed
        run["output_dir"] = f"{run['output_dir']}-s{seed}"
    return run, load_config(run["dataset_config"])


def filter_kwargs(config_cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only arguments the installed TRL version knows (its configs change between releases)."""
    names = {f.name for f in dataclasses.fields(config_cls)}
    dropped = sorted(set(kwargs) - names)
    if dropped:
        log.warning("%s: ignoring unsupported arguments %s", config_cls.__name__, dropped)
    return {k: v for k, v in kwargs.items() if k in names}


def precision_kwargs() -> dict[str, bool]:
    """Always explicit: recent TRL configs turn bf16 on unless told otherwise, which fails on CPU and T4."""
    import torch

    from nopeeking.eval.llm import native_bf16

    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    return {"bf16": True, "fp16": False} if native_bf16() else {"bf16": False, "fp16": True}


def lora_config(run: dict):
    from peft import LoraConfig

    lc = run.get("lora", {})
    return LoraConfig(
        r=lc.get("r", 16),
        lora_alpha=lc.get("alpha", 32),
        lora_dropout=lc.get("dropout", 0.05),
        target_modules=lc.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )


def warmup_kwargs(ratio: float) -> dict[str, float]:
    """Warm-up as a fraction of the steps: ``warmup_ratio`` in transformers 4, a float ``warmup_steps`` in 5."""
    from transformers import TrainingArguments

    names = {f.name for f in dataclasses.fields(TrainingArguments)}
    return {"warmup_ratio": ratio} if "warmup_ratio" in names else {"warmup_steps": ratio}


def trainer_args(run: dict) -> dict[str, Any]:
    t = run.get("train", {})
    return {
        "output_dir": run["output_dir"],
        "learning_rate": t.get("learning_rate", 1e-4),
        "per_device_train_batch_size": t.get("batch_size", 2),
        "gradient_accumulation_steps": t.get("grad_accum", 8),
        "num_train_epochs": t.get("epochs", 1),
        "max_steps": t.get("max_steps", -1),
        "lr_scheduler_type": "cosine",
        **warmup_kwargs(0.05),
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "seed": t.get("seed", 0),
        "gradient_checkpointing": t.get("gradient_checkpointing", True),
        **precision_kwargs(),
    }


def load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_policy(run: dict):
    """Base model, optionally with a previous LoRA adapter merged in (e.g. GRPO on top of SFT).

    bf16 weights where the GPU has bf16; otherwise fp32 master weights trained under fp16 autocast (T4)."""
    import torch
    from transformers import AutoModelForCausalLM

    from nopeeking.eval.llm import native_bf16

    dtype = torch.bfloat16 if native_bf16() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(run["base_model"], dtype=dtype)
    if run.get("init_adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, run["init_adapter"]).merge_and_unload()
    return model


def prompt_chars(tok, row, run: dict, horizon: int, direct: bool = False) -> int:
    """Filing excerpt length (characters) for one prompt: as long as possible (up to ``max_chars``) while the
    whole chat prompt fits ``max_prompt_tokens``. The teacher, the student and the evaluation all use it, so a
    student is trained and scored on exactly the excerpt its rationale was written from."""
    from nopeeking.eval.llm import fit_chars
    from nopeeking.prompts import direct_messages, reasoning_messages

    make = direct_messages if direct else reasoning_messages
    return fit_chars(
        tok,
        lambda c: make(row, max_chars=c, horizon=horizon),
        run.get("max_prompt_tokens", 1024),
        run.get("max_chars", 6000),
    )


def train_rows(cfg: DataConfig, splits: tuple[str, ...] = ("train",)) -> pd.DataFrame:
    df = pd.read_parquet(cfg.dataset_path)
    return df[df["split"].isin(splits)].reset_index(drop=True)


def save_run_card(run: dict, out_dir: str | Path, extra: dict | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    card = {k: v for k, v in run.items() if not k.startswith("_")} | (extra or {})
    (out / "run_config.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
