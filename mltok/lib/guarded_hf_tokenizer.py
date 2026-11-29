"""Boundary-guarded Hugging Face PreTrainedTokenizer wrapper for ML-MinGram."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from transformers import BatchEncoding, PreTrainedTokenizer
from transformers.utils import PaddingStrategy, TensorType

from .atomic import atomic_writer
from .backends import CHAT_TEMPLATE
from .mingram_core import ARTIFACT, MinGramBackend, load_mingram_backend

_IM_START = "<|im_start|>"
_IM_END = "<|im_end|>"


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

    def encode_plain(self, text: str) -> list[int]:
        """Encode untrusted plain text directly via backend without activating special tokens."""
        if not text:
            return []
        return list(self._backend.encode_offsets(text).ids)

    def _encode_chat_turn(
        self,
        conversation: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
    ) -> tuple[str, list[int], list[int]]:
        if not isinstance(conversation, list) or not conversation:
            raise ValueError("Conversation must be a non-empty list of message dicts")
        if add_generation_prompt and continue_final_message:
            raise ValueError("add_generation_prompt and continue_final_message cannot both be True")
        im_start_id = self._piece_to_id.get(_IM_START)
        im_end_id = self._piece_to_id.get(_IM_END)
        if im_start_id is None or im_end_id is None:
            raise ValueError("Vocabulary is missing required ChatML control tokens <|im_start|> / <|im_end|>")

        rendered_parts: list[str] = []
        ids: list[int] = []
        assistant_mask: list[int] = []
        newline_ids = self.encode_plain("\n")
        prompt_hdr_ids = self.encode_plain("assistant\n")

        for idx, msg in enumerate(conversation):
            if not isinstance(msg, dict):
                raise ValueError(f"Conversation message {idx} must be a dict")
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(role, str) or not role.strip():
                raise ValueError(f"Message {idx} 'role' must be a non-empty string")
            if _IM_START in role or _IM_END in role or any(sp in role for sp in self._backend.special_ids):
                raise ValueError(f"Message {idx} 'role' must not contain control token strings")
            if not isinstance(content, str):
                raise ValueError(f"Message {idx} 'content' must be a string")

            is_last = idx == len(conversation) - 1
            header = f"{role}\n"
            segment = f"{header}{content}"
            seg_enc = self._backend.encode_offsets(segment)
            seg_ids = list(seg_enc.ids)

            rendered_parts.append(f"{_IM_START}{segment}")
            ids.append(im_start_id)
            assistant_mask.append(0)

            if role == "assistant":
                hdr_len = len(header)
                for (_, end) in seg_enc.offsets:
                    assistant_mask.append(1 if end > hdr_len else 0)
            else:
                assistant_mask.extend([0] * len(seg_ids))
            ids.extend(seg_ids)

            if not (continue_final_message and is_last):
                rendered_parts.append(f"{_IM_END}\n")
                ids.append(im_end_id)
                assistant_mask.append(1 if role == "assistant" else 0)
                ids.extend(newline_ids)
                assistant_mask.extend([0] * len(newline_ids))

        if add_generation_prompt:
            rendered_parts.append(f"{_IM_START}assistant\n")
            ids.append(im_start_id)
            assistant_mask.append(0)
            ids.extend(prompt_hdr_ids)
            assistant_mask.extend([0] * len(prompt_hdr_ids))

        return "".join(rendered_parts), ids, assistant_mask

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]] | list[list[dict[str, Any]]],
        tools: list[dict | Any] | None = None,
        documents: list[dict[str, str]] | None = None,
        chat_template: str | None = None,
        add_generation_prompt: bool = False,
        continue_final_message: bool = False,
        tokenize: bool = True,
        padding: bool | str | PaddingStrategy = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | TensorType | None = None,
        return_dict: bool = True,
        return_assistant_tokens_mask: bool = False,
        tokenizer_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> str | list[str] | list[int] | list[list[int]] | BatchEncoding:
        """Render and tokenize chat conversations with strict segment-isolated literal control safety."""
        if chat_template is not None or tools is not None or documents is not None:
            return super().apply_chat_template(
                conversation,
                tools=tools,
                documents=documents,
                chat_template=chat_template,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                tokenize=tokenize,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
                return_dict=return_dict,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                tokenizer_kwargs=tokenizer_kwargs,
                **kwargs,
            )

        is_batched = isinstance(conversation, list) and bool(conversation) and isinstance(conversation[0], list)
        convs = conversation if is_batched else [conversation]
        results = [
            self._encode_chat_turn(
                conv,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )
            for conv in convs
        ]

        if not tokenize:
            rendered = [r[0] for r in results]
            return rendered if is_batched else rendered[0]

        encoded_ids = [r[1] for r in results]
        encoded_masks = [r[2] for r in results]
        if truncation and max_length is not None:
            encoded_ids = [ids[:max_length] for ids in encoded_ids]
            encoded_masks = [m[:max_length] for m in encoded_masks]

        if not return_dict:
            if return_tensors is not None or (padding and is_batched):
                pass
            else:
                return encoded_ids if is_batched else encoded_ids[0]

        payload: dict[str, Any] = {"input_ids": encoded_ids if is_batched else encoded_ids[0]}
        if return_assistant_tokens_mask:
            payload["assistant_masks"] = encoded_masks if is_batched else encoded_masks[0]

        if is_batched:
            batch = self.pad(
                payload,
                padding=padding if padding is not False else False,
                max_length=max_length if padding == "max_length" else None,
                return_attention_mask=True,
                return_tensors=return_tensors,
            )
            if not return_dict:
                return batch["input_ids"]
            return batch

        if padding == "max_length" and max_length is not None:
            padded = self.pad(
                {"input_ids": [encoded_ids[0]], **({"assistant_masks": [encoded_masks[0]]} if return_assistant_tokens_mask else {})},
                padding="max_length",
                max_length=max_length,
                return_attention_mask=True,
                return_tensors=return_tensors,
            )
            if not return_dict:
                return padded["input_ids"]
            return padded

        att = [1] * len(encoded_ids[0])
        single: dict[str, Any] = {"input_ids": encoded_ids[0], "attention_mask": att}
        if return_assistant_tokens_mask:
            single["assistant_masks"] = encoded_masks[0]
        if return_tensors is not None:
            single_batch = self.pad(
                {"input_ids": [encoded_ids[0]], **({"assistant_masks": [encoded_masks[0]]} if return_assistant_tokens_mask else {})},
                padding=False,
                return_attention_mask=True,
                return_tensors=return_tensors,
            )
            return single_batch if return_dict else single_batch["input_ids"]
        return BatchEncoding(single) if return_dict else encoded_ids[0]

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
