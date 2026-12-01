"""Candidate C: ML-MinGram (Akshara-Safe Guarded-BPE-Seeded Hard-EM Unigram)."""

import hashlib
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import islice
from pathlib import Path

from mltok.contracts import Algorithm
from mltok.lib.artifact_paths import extended_path
from mltok.lib.bpe_core import CONFIDENCE_SCALE
from mltok.lib.hybrid_units_v2 import select_alphabet_v2
from mltok.lib.io import data_fingerprint, iter_docs
from mltok.lib.mingram_checkpoint import (
    CHECKPOINT_SCHEMA,
    CheckpointManager,
    train_mingram_unigram_resumable,
    validate_mingram_state,
)
from mltok.lib.mingram_core import (
    MinGramBackend,
    SCHEMA,
    UniformPrefixMinGramBackend,
    export_hf_unigram_json,
    load_mingram_backend,
    mingram_encoder_identity,
    train_mingram_unigram,
)
from mltok.lib.mom_backend import (
    implementation_identity,
    preprocessing,
    pretokenizer_split,
    runtime_identity,
)
from mltok.lib.orthographic_guard import guarded_examples
from mltok.lib.orthographic_units import merge_domains
from mltok.lib.picky_training import fit
from mltok.lib.uniform_prefix import ESC, SP, encode_transport
from mltok.registry import keyhash, register


@register("algorithm", "ml_mingram")
class MLMinGram(Algorithm):
    """BPE-seeded Hard-EM Unigram tokenizer with orthographic guard and lossless HF export."""

    needs_word_counts = False
    uses_pretokenizer = True
    contract_vocab = 1200

    def __init__(
        self,
        seed_multiplier=1.15,
        guard_milli=1000,
        akshara_guard_milli=1000,
        picky_threshold_milli=900,
        alphabet_coverage=0.9999,
        shrink_factor=0.75,
        em_iters=2,
        final_em_iters=2,
        filter_malayalam_dangling=True,
        uniform_prefix="auto",
        export_hf_json=True,
        hybrid_min_count=8,
        atom_cap=512,
        require_full_vocabulary=False,
        stage4_bare_akshara_seed_limit=0,
    ):
        if not isinstance(seed_multiplier, (int, float)) or isinstance(seed_multiplier, bool) or seed_multiplier < 1.0:
            raise ValueError("seed_multiplier must be >= 1.0")
        if type(guard_milli) is not int or not 0 <= guard_milli <= CONFIDENCE_SCALE:
            raise ValueError("guard_milli must be in 0..1000 thousandths")
        if type(akshara_guard_milli) is not int or akshara_guard_milli < 0:
            raise ValueError("akshara_guard_milli must be a non-negative integer")
        if picky_threshold_milli is not None and (
            type(picky_threshold_milli) is not int or not 1 <= picky_threshold_milli <= CONFIDENCE_SCALE
        ):
            raise ValueError("picky_threshold_milli must be in 1..1000 thousandths")
        if not 0 < alphabet_coverage <= 1:
            raise ValueError("alphabet_coverage must be within (0, 1]")
        if not 0 < shrink_factor <= 1:
            raise ValueError("shrink_factor must be within (0, 1]")
        if type(em_iters) is not int or em_iters < 1 or type(final_em_iters) is not int or final_em_iters < 0:
            raise ValueError("em_iters must be >= 1 and final_em_iters >= 0")
        if type(filter_malayalam_dangling) is not bool or type(export_hf_json) is not bool:
            raise ValueError("filter_malayalam_dangling and export_hf_json must be booleans")
        if uniform_prefix != "auto" and type(uniform_prefix) is not bool:
            raise ValueError("uniform_prefix must be 'auto', True, or False")
        if type(hybrid_min_count) is not int or hybrid_min_count < 1 or type(atom_cap) is not int or atom_cap < 0:
            raise ValueError("Invalid hybrid atom selection parameters")

        self.seed_multiplier = float(seed_multiplier)
        self.guard_milli = guard_milli
        self.akshara_guard_milli = akshara_guard_milli
        self.picky_threshold_milli = picky_threshold_milli
        self.alphabet_coverage = float(alphabet_coverage)
        self.shrink_factor = float(shrink_factor)
        self.em_iters = em_iters
        self.final_em_iters = final_em_iters
        self.filter_malayalam_dangling = filter_malayalam_dangling
        self.uniform_prefix = uniform_prefix
        self.export_hf_json = export_hf_json
        self.hybrid_min_count = hybrid_min_count
        self.atom_cap = atom_cap
        self.require_full_vocabulary = require_full_vocabulary
        if type(stage4_bare_akshara_seed_limit) is not int or stage4_bare_akshara_seed_limit < 0:
            raise ValueError("stage4_bare_akshara_seed_limit must be a nonnegative integer")
        self.stage4_bare_akshara_seed_limit = stage4_bare_akshara_seed_limit

    @staticmethod
    def variant_label(spec):
        return "ml_mingram-" + keyhash(spec)[:12]

    @staticmethod
    def fingerprint_dependencies():
        return {
            **runtime_identity(),
            **mingram_encoder_identity(),
            **implementation_identity(
                "hybrid_units_v2.py",
                "orthographic_guard.py",
                "picky_training.py",
                "io.py",
                "mingram_checkpoint.py",
            ),
        }

    def _use_uniform_prefix(self, pretokenizer):
        if self.uniform_prefix == "auto":
            return pretokenizer is not None and getattr(pretokenizer, "name", "") == "lossless_word_prefix"
        return bool(self.uniform_prefix)

    def train(self, ctx):
        ctx = replace(ctx, out_dir=extended_path(ctx.out_dir))
        native = preprocessing(ctx.normalizer, ctx.pretokenizer)
        use_uniform = self._use_uniform_prefix(ctx.pretokenizer)

        def presplit(text):
            return pretokenizer_split(native.pre_tokenizer, text)

        limit = ctx.resources.get("max_docs_per_shard", 0)
        max_types = ctx.resources.get("max_word_types", 0)
        augmentation_limit = self.stage4_bare_akshara_seed_limit
        if augmentation_limit and (max_types or limit):
            raise ValueError("Stage 4 requires uncapped types and whole training shards")
        data_fp = data_fingerprint(ctx.shard_paths)
        target_lexical_vocab = ctx.vocab - len(ctx.specials) - 256
        if target_lexical_vocab < 2:
            raise ValueError("ML-MinGram requires lexical capacity above fallback")

        seed_vocab = max(ctx.vocab, int(round(ctx.vocab * self.seed_multiplier)))
        seed_budget = seed_vocab - len(ctx.specials) - 256
        extra_forced = (SP, ESC) if use_uniform else ()

        enable_ckpt = bool(ctx.resources.get("checkpoint", True))
        ckpt_dir = ctx.resources.get("checkpoint_dir") or (Path(ctx.out_dir) / ".checkpoints")
        ckpt_mgr = None
        state_stage = None
        state_payload: dict = {}
        on_ckpt = ctx.resources.get("_on_checkpoint")
        if enable_ckpt:
            compat_key = keyhash(
                CHECKPOINT_SCHEMA,
                data_fp,
                native.to_str(),  # identity of the actual compiled normalizer and pretokenizer
                self.fingerprint_dependencies(),
                ctx.vocab,
                list(ctx.specials),
                use_uniform,
                limit,
                max_types,
                self.seed_multiplier,
                self.guard_milli,
                self.akshara_guard_milli,
                self.picky_threshold_milli,
                self.alphabet_coverage,
                self.shrink_factor,
                self.em_iters,
                self.final_em_iters,
                self.filter_malayalam_dangling,
                self.hybrid_min_count,
                self.atom_cap,
            )
            validate = partial(validate_mingram_state, seed_budget=seed_budget, forced=extra_forced)
            if augmentation_limit:
                from mltok.lib.stage4_seed import validate_augmented_state

                compat_key = keyhash(compat_key, augmentation_limit, implementation_identity("stage4_seed.py"))
                validate = partial(validate_augmented_state, seed_budget=seed_budget, forced=extra_forced,
                                   limit=augmentation_limit)
            keep_gens = int(ctx.resources.get("checkpoint_keep", 2))
            ckpt_mgr = CheckpointManager(
                ckpt_dir, compat_key=compat_key, keep_generations=keep_gens,
                validate=validate,
            )
            loaded = ckpt_mgr.load_latest()
            if loaded is not None:
                state_stage, state_payload = loaded

        if "counts" in state_payload and "exposure" in state_payload:
            counts = Counter(state_payload["counts"])
            exposure = Counter(state_payload["exposure"])
        else:
            counts, exposure = Counter(), Counter()
            for shard in ctx.shard_paths:
                for raw, _ in islice(iter_docs(shard), limit or None):
                    canonical_text = native.normalizer.normalize_str(raw)
                    exposure.update(
                        documents=1,
                        raw_bytes=len(raw.encode("utf-8")),
                        canonical_bytes=len(canonical_text.encode("utf-8")),
                    )
                    surface = encode_transport(canonical_text) if use_uniform else canonical_text
                    counts.update(merge_domains(surface, presplit))
            if not counts:
                raise ValueError("ML-MinGram requires a nonempty corpus and lexical capacity above fallback")
            state_payload = {"counts": dict(counts), "exposure": dict(exposure)}
            if ckpt_mgr is not None:
                ckpt_mgr.save("corpus_counts", state_payload)
            if on_ckpt is not None:
                on_ckpt("corpus_counts", 0)

        selected = sorted(counts.items(), key=lambda row: (-row[1], row[0]))
        if max_types:
            selected = selected[:max_types]

        if "alphabet" in state_payload and "atoms" in state_payload and "unit_coverage" in state_payload:
            alphabet = list(state_payload["alphabet"])
            atoms = list(state_payload["atoms"])
            unit_coverage = float(state_payload["unit_coverage"])
        else:
            alphabet, atoms, unit_coverage = select_alphabet_v2(
                counts,
                "hybrid",
                min(target_lexical_vocab // 2, seed_budget // 2),
                self.alphabet_coverage,
                self.hybrid_min_count,
                self.atom_cap,
                extra_forced=extra_forced,
            )
            state_payload = {
                **state_payload,
                "alphabet": alphabet,
                "atoms": atoms,
                "unit_coverage": unit_coverage,
            }
            if ckpt_mgr is not None:
                ckpt_mgr.save("alphabet", state_payload)
            if on_ckpt is not None:
                on_ckpt("alphabet", 0)

        if "seed_vocabulary" in state_payload and "seed_info" in state_payload:
            seed_vocabulary = list(state_payload["seed_vocabulary"])
            seed_info = dict(state_payload["seed_info"])
            fallback_bytes = int(state_payload["fallback_bytes"])
            weighted_sites = int(state_payload["weighted_sites"])
        else:
            examples, fallback_bytes, weighted_sites = guarded_examples(selected, alphabet, atoms)
            seed_program, seed_info = fit(
                alphabet,
                examples,
                seed_budget,
                threshold=self.picky_threshold_milli,
                penalty=self.guard_milli,
            )
            seed_vocabulary = list(seed_program.vocabulary())
            state_payload = {
                **state_payload,
                "seed_vocabulary": seed_vocabulary,
                "seed_info": dict(seed_info),
                "fallback_bytes": int(fallback_bytes),
                "weighted_sites": int(weighted_sites),
            }
            if ckpt_mgr is not None:
                ckpt_mgr.save("seed_bpe", state_payload)
            if on_ckpt is not None:
                on_ckpt("seed_bpe", 0)

        augmentation = None
        if augmentation_limit:
            from mltok.lib.stage4_seed import select_bare_aksharas

            augmentation = state_payload.get("stage4_seed")
            if augmentation is None:
                augmentation = select_bare_aksharas(counts, seed_vocabulary, augmentation_limit)
                state_payload = {**state_payload, "stage4_seed": augmentation}
            seed_vocabulary = seed_vocabulary + [row["unit"] for row in augmentation["selected_units"]]

        selected_counts = dict(selected)
        protected = set(alphabet) | set(extra_forced)
        if ckpt_mgr is not None or on_ckpt is not None:
            scores, em_stats = train_mingram_unigram_resumable(
                selected_counts,
                seed_vocabulary,
                target_vocab=target_lexical_vocab,
                protected=protected,
                shrink_factor=self.shrink_factor,
                em_iters=self.em_iters,
                final_em_iters=self.final_em_iters,
                filter_malayalam_dangling=self.filter_malayalam_dangling,
                akshara_guard_milli=self.akshara_guard_milli,
                checkpoint_mgr=ckpt_mgr,
                initial_state=(state_stage or "seed_bpe", state_payload),
                on_checkpoint=on_ckpt,
            )
        else:
            scores, em_stats = train_mingram_unigram(
                selected_counts,
                seed_vocabulary,
                target_vocab=target_lexical_vocab,
                protected=protected,
                shrink_factor=self.shrink_factor,
                em_iters=self.em_iters,
                final_em_iters=self.final_em_iters,
                filter_malayalam_dangling=self.filter_malayalam_dangling,
                akshara_guard_milli=self.akshara_guard_milli,
            )

        occupied = len(scores) + len(ctx.specials) + 256
        if (self.require_full_vocabulary or augmentation_limit) and occupied != ctx.vocab:
            raise ValueError(f"ML-MinGram filled {occupied} of {ctx.vocab} requested slots")

        fallback_cost = max(20.0, -min(scores.values(), default=-10.0) + 5.0)
        pre_json = json.loads(native.to_str())
        artifact = {
            "schema": SCHEMA,
            "runtime": runtime_identity(),
            "encoder": mingram_encoder_identity(),
            "vocab_size": ctx.vocab,
            "specials": list(ctx.specials),
            "uniform_prefix": use_uniform,
            "atoms": atoms,
            "initial": alphabet,
            "scores": scores,
            "fallback_cost": fallback_cost,
            "preprocessing": pre_json,
            "data_fingerprint": data_fingerprint(ctx.shard_paths),
            "seed_multiplier": self.seed_multiplier,
            "orthographic_guard_milli": self.guard_milli,
            "akshara_guard_milli": self.akshara_guard_milli,
            "picky_threshold_milli": self.picky_threshold_milli,
            "alphabet_coverage": self.alphabet_coverage,
        }
        backend_cls = UniformPrefixMinGramBackend if use_uniform else MinGramBackend
        backend = backend_cls(artifact)
        backend.save(ctx.out_dir)

        hf_report = None
        if self.export_hf_json:
            hf_report = export_hf_unigram_json(
                backend,
                ctx.out_dir,
                hf_normalizer=ctx.normalizer.hf(),
                hf_pretokenizer=ctx.pretokenizer.hf(),
                specials=list(ctx.specials),
                uniform_prefix=use_uniform,
            )

        augmentation_metadata = {}
        if augmentation is not None:
            from mltok.lib.atomic import atomic_writer
            from mltok.lib.mingram_core import is_malayalam_dangling
            from mltok.lib.stage4_seed import RECEIPT

            chosen = [row["unit"] for row in augmentation["selected_units"]]
            after_filter = [unit for unit in chosen if not self.filter_malayalam_dangling
                            or unit in protected or not is_malayalam_dangling(unit)]
            survivors = [unit for unit in chosen if unit in scores]
            receipt = {**augmentation, "post_dangling_filter_count": len(after_filter),
                       "surviving_final_vocab_count": len(survivors), "surviving_units": survivors}
            path = Path(ctx.out_dir) / RECEIPT
            data = (json.dumps(receipt, sort_keys=True, ensure_ascii=False) + "\n").encode()
            try:
                with atomic_writer(path, overwrite=False) as stream:
                    stream.write(data)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError("Existing Stage 4 augmentation receipt differs") from None
            augmentation_metadata = {"stage4_seed_augmentation": {"file": RECEIPT,
                                                                  "sha256": hashlib.sha256(data).hexdigest()}}

        return backend, {
            **augmentation_metadata,
            **exposure,
            **em_stats,
            "seed_budget": seed_budget,
            "seed_stop_reason": seed_info["stop_reason"],
            "seed_merges": seed_info["n_merges"],
            "seed_removed": seed_info["n_removed"],
            "occupied_vocab": occupied,
            "protected_atoms": len(atoms),
            "initial_unit_coverage": unit_coverage,
            "training_fallback_ids_on_selected_types": fallback_bytes,
            "word_types_used": len(selected),
            "word_mass_covered": sum(c for _, c in selected) / sum(counts.values()),
            "guarded_internal_sites": weighted_sites if self.guard_milli else 0,
            "uniform_prefix": use_uniform,
            "hf_export": hf_report,
        }

    def load(self, out_dir, normalizer):
        return load_mingram_backend(Path(out_dir))
