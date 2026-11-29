"""Boundary-guarded Hugging Face PreTrainedTokenizer wrapper for ML-MinGram."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizer

from .atomic import atomic_writer
from .backends import CHAT_TEMPLATE
from .mingram_core import ARTIFACT, MinGramBackend, load_mingram_backend


class GuardedMinGramPreTrainedTokenizer(PreTrainedTokenizer):
    """Transformers-compatible PreTrainedTokenizer preserving ML-MinGram Akshara & transport guarantees.

    Unlike `PreTrainedTokenizerFast` over the exported Unigram `tokenizer.json`, this wrapper
    routes text tokenization and decoding directly through `MinGramBackend` /
    `UniformPrefixMinGramBackend`, enforcing exact `akshara_guard_milli` Viterbi penalties,
    uniform-prefix transport round-trips, and `split_special_tokens=True` by default on plain text.
    """

    vocab_files_names = {"mingram_file": ARTIFACT}
    model_input_names = ["input_ids", "attention_mask"]

    def __init__(
        self,
        mingram_file: str | os.PathLike[str] | None = None,
        *,
        mingram_backend: MinGramBackend | None = None,
        bos_token: str | None = None,
        eos_token: str | None = None,
        unk_token: str | None = None,
        pad_token: str | None = None,
        additional_special_tokens: list[str] | None = None,
        split_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
        chat_template: str | None = None,
        **kwargs: Any,
    ) -> None:
        # transformers >=5.x passes `backend="tokenizers"` via tokenizer_config.json / from_pretrained
        kwargs.pop("backend", None)
        kwargs.pop("tokenizer_class", None)
        if mingram_backend is None:
            if mingram_file is None:
                raise ValueError("Provide either `mingram_file` (path to ml-mingram.json) or `mingram_backend`")
            mpath = Path(mingram_file)
            art_dir = mpath.parent if mpath.is_file() else mpath
            loaded_backend = load_mingram_backend(art_dir)
            self._source_mingram_file: Path | None = art_dir / ARTIFACT
        else:
            mpath = Path(mingram_file) if mingram_file is not None else None
            self._source_mingram_file = mpath
            loaded_backend = mingram_backend

        self._backend = loaded_backend
        self._id_to_piece = list(loaded_backend._pieces)
        self._piece_to_id = {piece: idx for idx, piece in enumerate(self._id_to_piece)}
        if len(self._piece_to_id) != len(self._id_to_piece):
            raise ValueError("Duplicate piece strings encountered in ML-MinGram vocabulary")

        specials = list(loaded_backend.special_ids)
        bos_token = bos_token if bos_token is not None else ("<s>" if "<s>" in loaded_backend.special_ids else None)
        eos_token = eos_token if eos_token is not None else ("</s>" if "</s>" in loaded_backend.special_ids else None)
        unk_token = unk_token if unk_token is not None else ("<unk>" if "<unk>" in loaded_backend.special_ids else None)
        pad_token = pad_token if pad_token is not None else ("<pad>" if "<pad>" in loaded_backend.special_ids else None)
        if additional_special_tokens is None:
            core = {bos_token, eos_token, unk_token, pad_token}
            additional_special_tokens = [s for s in specials if s not in core]

        kwargs.setdefault("model_max_length", 1_000_000_000)
        super().__init__(
            bos_token=bos_token,
            eos_token=eos_token,
            unk_token=unk_token,
            pad_token=pad_token,
            additional_special_tokens=additional_special_tokens,
            split_special_tokens=split_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            chat_template=chat_template if chat_template is not None else CHAT_TEMPLATE,
            **kwargs,
        )

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_piece)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._piece_to_id)

    def _tokenize(self, text: str, **kwargs: Any) -> list[str]:
        if not text:
            return []
        return list(self._backend.encode_offsets(text).tokens)

    def _convert_token_to_id(self, token: str) -> int:
        if token in self._piece_to_id:
            return self._piece_to_id[token]
        return self._backend.unk_id

    def _convert_id_to_token(self, index: int) -> str:
        if 0 <= index < len(self._id_to_piece):
            return self._id_to_piece[index]
        raise IndexError(f"Token ID out of occupied vocab range [0, {len(self._id_to_piece)}): {index}")

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]:
        if token_ids_1 is None:
            return list(token_ids_0)
        return list(token_ids_0) + list(token_ids_1)

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]:
        if already_has_special_tokens:
            controls = self._backend._control_ids
            ids = token_ids_0 if token_ids_1 is None else (list(token_ids_0) + list(token_ids_1))
            return [1 if int(i) in controls else 0 for i in ids]
        n = len(token_ids_0) + (len(token_ids_1) if token_ids_1 is not None else 0)
        return [0] * n

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        ids = [self._convert_token_to_id(tok) for tok in tokens]
        return self._backend.decode(ids)

    def _decode(
        self,
        token_ids: int | list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
        spaces_between_special_tokens: bool = False,
        **kwargs: Any,
    ) -> str:
        if isinstance(token_ids, int):
            ids = [token_ids]
        else:
            ids = [int(i) for i in token_ids]
        if not ids:
            return ""
        if not skip_special_tokens:
            return self._backend.decode(ids)

        controls = self._backend._control_ids
        parts: list[str] = []
        chunk: list[int] = []
        for idx in ids:
            if idx in controls:
                if chunk:
                    parts.append(self._backend.decode(chunk))
                    chunk.clear()
            else:
                chunk.append(idx)
        if chunk:
            parts.append(self._backend.decode(chunk))
        return "".join(parts)

    def save_vocabulary(
        self, save_directory: str, filename_prefix: str | None = None
    ) -> tuple[str, ...]:
        out_dir = Path(save_directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{filename_prefix}-{ARTIFACT}" if filename_prefix else ARTIFACT
        dest = out_dir / fname
        payload = (json.dumps(self._backend.artifact, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        if dest.exists() and dest.read_bytes() == payload:
            return (str(dest),)
        with atomic_writer(dest, overwrite=True) as stream:
            stream.write(payload)
        # Preserve optional sibling metadata if reloading from a full export folder
        if self._source_mingram_file is not None:
            hf_json = self._source_mingram_file.parent / "tokenizer.json"
            dst_hf = out_dir / "tokenizer.json"
            if hf_json.is_file() and not dst_hf.exists():
                shutil.copy2(hf_json, dst_hf)
        return (str(dest),)
