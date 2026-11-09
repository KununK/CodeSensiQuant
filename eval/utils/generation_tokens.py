"""Preserve native Mistral special tokens and continuation whitespace."""
from __future__ import annotations

from typing import Any


def tokenize_prompt(model: Any, tokenizer: Any, prompt: str) -> Any:
    if getattr(model.config, "model_type", None) == "mistral":
        bos = tokenizer.bos_token
        return tokenizer(prompt, return_tensors="pt", add_special_tokens=not (bos and prompt.startswith(bos)))
    return tokenizer(prompt, return_tensors="pt")


def decode_continuation(model: Any, tokenizer: Any, input_ids: Any, output_ids: Any) -> str:
    if getattr(model.config, "model_type", None) == "mistral":
        # Decoding a SentencePiece suffix alone can remove its first space.
        kwargs = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
        prefix = tokenizer.decode(input_ids, **kwargs)
        complete = tokenizer.decode(output_ids, **kwargs)
        if not complete.startswith(prefix):
            raise ValueError("Mistral decoded output does not preserve its input prefix")
        return complete[len(prefix):]
    return tokenizer.decode(output_ids[len(input_ids):], skip_special_tokens=True)
