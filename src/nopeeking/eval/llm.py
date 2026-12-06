"""Zero-shot Yes/No scoring of any Hugging Face causal LM with one forward pass per filing.

P(up) = P(Yes) / (P(Yes) + P(No)) from the next-token distribution after the chat prompt. ``mass`` =
P(Yes) + P(No) tells how much the model actually follows the answer format.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np

log = logging.getLogger(__name__)

YES_WORDS = ("Yes", " Yes", "yes", " yes", "YES")
NO_WORDS = ("No", " No", "no", " no", "NO")


def chat_text(tok, messages: list[dict[str, str]]) -> str:
    """Chat prompt ending with the assistant turn. ``enable_thinking=False`` turns off Qwen3-style thinking
    blocks so the first generated token is the answer; templates that do not know the flag ignore it."""
    if not tok.chat_template:
        return "\n\n".join(m["content"] for m in messages) + "\nAnswer:"
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def native_bf16() -> bool:
    """bf16 in hardware (Ampere or newer). ``torch.cuda.is_bf16_supported()`` also says yes on a T4, where bf16
    is emulated and several times slower than fp16."""
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def fit_chars(
    tok, make_messages: Callable[[int], list[dict[str, str]]], max_tokens: int, max_chars: int
) -> int:
    """Largest filing excerpt (in characters, at most ``max_chars``) whose chat prompt fits ``max_tokens``.

    Prompts are sized here instead of being cut by the tokenizer: a right cut drops the question and the answer
    format at the end of the prompt, a left cut drops the system prompt.
    """
    chars = max_chars
    for _ in range(10):
        n = len(tok.encode(chat_text(tok, make_messages(chars)), add_special_tokens=False))
        if n <= max_tokens or chars <= 200:
            return chars
        chars = max(200, int(chars * max_tokens / n * 0.95))
    return chars


def load_model(
    model_id: str,
    device: str | None = None,
    dtype: str = "auto",
    adapter: str | None = None,
    init_adapter: str | None = None,
):
    """Tokenizer and model, with an optional LoRA ``adapter``. ``init_adapter`` is merged into the base weights
    first: an adapter trained on top of another one (DPO and GRPO start from the hindsight-SFT adapter, see
    ``train.common.load_policy``) only means something on the weights it was trained on."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs: dict = {}
    if dtype == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
        kwargs["device_map"] = "auto"
    else:
        if dtype == "auto":
            if device == "cpu":
                torch_dtype = torch.float32
            else:
                torch_dtype = torch.bfloat16 if native_bf16() else torch.float16
        else:
            torch_dtype = getattr(torch, dtype)
        kwargs["dtype"] = torch_dtype
        if device == "cuda" and torch.cuda.device_count() > 1:
            kwargs["device_map"] = "auto"
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, init_adapter).merge_and_unload()
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()
    return tok, model, device


class YesNoScorer:
    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        dtype: str = "auto",
        max_input_tokens: int = 768,
        adapter: str | None = None,
        init_adapter: str | None = None,
    ) -> None:
        import torch

        self.torch = torch
        self.tok, self.model, self.device = load_model(model_id, device, dtype, adapter, init_adapter)
        self.max_input_tokens = max_input_tokens
        self.yes_ids = self._first_ids(YES_WORDS)
        self.no_ids = self._first_ids(NO_WORDS)
        if set(self.yes_ids) & set(self.no_ids):
            raise ValueError("Yes/No first tokens overlap for this tokenizer")
        if self.device == "cpu":
            torch.set_num_threads(max(1, torch.get_num_threads()))

    def _first_ids(self, words: Sequence[str]) -> list[int]:
        """First token of each answer word, skipping whitespace-only pieces: SentencePiece tokenizers
        (Llama, Phi-3) encode " Yes" as ["▁", "Yes"], and that bare "▁" would be shared with " No"."""
        ids = set()
        for w in words:
            toks = [t for t in self.tok.encode(w, add_special_tokens=False) if self.tok.decode([t]).strip()]
            if toks:
                ids.add(toks[0])
        return sorted(ids)

    def render(self, messages: list[dict[str, str]]) -> list[int]:
        return self.tok.encode(chat_text(self.tok, messages), add_special_tokens=False)

    def encode(self, make_messages: Callable[[int], list[dict[str, str]]]) -> list[int]:
        """Shrink the filing text (not the question) until the prompt fits ``max_input_tokens``."""
        chars = self.max_input_tokens * 4
        ids = self.render(make_messages(chars))
        for _ in range(8):
            if len(ids) <= self.max_input_tokens:
                return ids
            chars = max(200, int(chars * self.max_input_tokens / len(ids) * 0.95))
            ids = self.render(make_messages(chars))
        return ids

    def _last_logits(self, input_ids, attn, pos):
        """Next-token logits at the last position only. Asking the model for every position costs
        batch x length x vocabulary floats (about 1.5 GB for Qwen at 4 x 600 tokens), which is what pushed
        3B models out of memory on 16 GB CPU runners; ``logits_to_keep`` skips that (older transformers
        call it ``num_logits_to_keep``, and models without it fall back to the full computation)."""
        kwargs = {"input_ids": input_ids, "attention_mask": attn, "position_ids": pos}
        if not hasattr(self, "_keep_key"):
            for key in ("logits_to_keep", "num_logits_to_keep"):
                try:
                    out = self.model(**kwargs, **{key: 1})
                except TypeError:
                    continue
                self._keep_key = key
                return out.logits[:, -1, :]
            self._keep_key = None
        extra = {self._keep_key: 1} if self._keep_key else {}
        return self.model(**kwargs, **extra).logits[:, -1, :]

    def score(self, batch_ids: list[list[int]], batch_size: int = 4) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        order = np.argsort([len(x) for x in batch_ids])
        p_up = np.empty(len(batch_ids))
        mass = np.empty(len(batch_ids))
        pad = self.tok.pad_token_id
        dev = next(self.model.parameters()).device
        with torch.no_grad():
            for i in range(0, len(order), batch_size):
                idx = order[i : i + batch_size]
                seqs = [batch_ids[j] for j in idx]
                width = max(len(s) for s in seqs)
                input_ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=dev)
                attn = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=dev)
                pos = (attn.cumsum(-1) - 1).clamp(min=0)
                logits = self._last_logits(input_ids, attn, pos)
                probs = logits.float().softmax(-1)
                py = probs[:, self.yes_ids].sum(-1)
                pn = probs[:, self.no_ids].sum(-1)
                p_up[idx] = (py / (py + pn).clamp(min=1e-12)).cpu().numpy()
                mass[idx] = (py + pn).cpu().numpy()
        return p_up, mass
