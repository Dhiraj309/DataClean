#!/usr/bin/env python3
"""4-stage Q&A streaming data preparation, scrubbing, decontamination, and packing CLI.

Produces TrainLM-compatible packed shards (explicit_v1 uint32/uint16 + uint64
document offsets + Stage 3 TokenSidecar loss_mask/target_ids) and Stage 4
preference / GRPO JSONL files aligned with TrainLM's 25B English Q&A strategy.
"""
from __future__ import annotations

import os

# Prevent libtpu autoloading or MDS probing on CPU / TPU VMs
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("DATASETS_VERBOSITY", "error")
os.environ.setdefault("TQDM_DISABLE", "1")

import argparse
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import queue
import random
import shutil
import sys
import threading
import time
from typing import Any

_NOISY_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "huggingface_hub",
    "datasets",
    "fsspec",
    "urllib3",
    "transformers",
)


def configure_quiet_logging(verbose: bool = False) -> None:
    """Silence third-party HTTP/HF/tqdm progress spam unless --verbose is requested."""
    level = logging.INFO if verbose else logging.ERROR
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(level)
    if verbose:
        os.environ.pop("TQDM_DISABLE", None)
    else:
        os.environ["TQDM_DISABLE"] = "1"
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
        try:
            from huggingface_hub.utils import logging as hf_logging

            hf_logging.set_verbosity_error()
        except Exception:
            pass
        try:
            from datasets.utils import logging as ds_logging

            ds_logging.set_verbosity_error()
        except Exception:
            pass


configure_quiet_logging(verbose=False)

from qna_scrubber import (
    DEFAULT_EVAL_BENCHMARK_PATH,
    SMOLTALK2_MID_SPLITS,
    SMOLTALK2_PREFERENCE_ENGLISH_NO_THINK_SPLITS,
    SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST,
    build_eval_13gram_index,
    clean_and_filter_document,
    deduplicate_and_decontaminate_preferences,
    deduplicate_and_decontaminate_sft,
    filter_smoltalk2_mid_conversation,
    filter_smoltalk2_sft_trajectory,
    has_ngram_overlap,
    is_allowed_smoltalk2_split,
    is_python_source,
)
from qna_parquet_stream import (
    QnaParquetDomainReader,
    SingleFilePrefetcher,
    discover_source_parquet_files,
)
from qna_shard_writer import (
    AsyncShardBatchUploader,
    PackedShardSummary,
    default_remote_cursor_path,
    enable_hf_xet,
    load_hf_resume_state,
    load_pack_cursor,
    pack_token_documents_to_shards,
    pull_and_decompress_shards,
    save_pack_cursor,
    upload_and_prune_shard_batch,
)

REPO_ROOT = Path(__file__).resolve().parent


def default_worker_count() -> int:
    """Default worker count reserving 2 cores for stream prefetch & async upload."""
    return max(1, min((os.cpu_count() or 2) - 2, 22))

# Reserved Q&A special tokens matching TrainLM/src/trainlm/qna/tokenizer.py
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SEARCH_OPEN_TOKEN = "<|search|>"
SEARCH_CLOSE_TOKEN = "</|search|>"
PYTHON_OPEN_TOKEN = "<|python|>"
PYTHON_CLOSE_TOKEN = "</|python|>"
TOOL_OUT_OPEN_TOKEN = "<|tool_out|>"
TOOL_OUT_CLOSE_TOKEN = "</|tool_out|>"
END_TOKEN = "<|end|>"

REQUIRED_TOOL_TOKENS: tuple[str, ...] = (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SEARCH_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    PYTHON_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    END_TOKEN,
    PAD_TOKEN,
    EOS_TOKEN,
)

FINEPDFS_DCLM_FINEWEB_REPO = "HuggingFaceFW/finepdfs_edu_50BT-dclm_30BT-fineweb_edu_20BT-shuffled"
FINEPHRASE_REPO = "HuggingFaceFW/finephrase"
STARCODERDATA_REPO = "bigcode/starcoderdata"
FINEMATH_REPO = "HuggingFaceTB/finemath"
SMOLTALK2_REPO = "HuggingFaceTB/smoltalk2"
SWALLOW_MATH_V2_REPO = "tokyotech-llm/swallow-math-v2"
SWALLOW_CODE_V2_REPO = "tokyotech-llm/swallow-code-v2"

STAGE1_STARCODER_DEFAULT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("python", 0.07),
    ("markdown", 0.03),
    ("sql", 0.01),
    ("javascript", 0.01),
)


@dataclass(frozen=True, slots=True)
class CorpusSourceSpec:
    """Declarative weighted Hugging Face streaming source."""

    repo_id: str
    config_name: str | None = None
    data_dir: str | None = None
    split: str = "train"
    weight: float = 1.0
    text_columns: tuple[str, ...] = ("text", "content")
    gated: bool = False
    is_code: bool = False
    is_python: bool = False
    format_messages: bool = False
    max_mid_tokens: int | None = None
    min_chars: int = 150
    max_chars: int = 200_000
    drop_overlong: bool = False
    local_files: tuple[str, ...] | None = None


def _resolve_hf_token(hf_token: str | None = None) -> str | None:
    if hf_token is not None and str(hf_token).strip():
        return str(hf_token).strip()
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_tok.strip() if env_tok and env_tok.strip() else None


def _is_auth_or_gated_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "unauthorized" in msg
        or "must be authenticated" in msg
        or "access to dataset" in msg
    )


def _open_streaming_dataset(
    spec: CorpusSourceSpec,
    *,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Any:
    enable_hf_xet()
    if loader_fn is None:
        from datasets import load_dataset

        active_loader = load_dataset
    else:
        active_loader = loader_fn

    token = _resolve_hf_token(hf_token)
    kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.data_dir is not None:
        kwargs["data_dir"] = spec.data_dir
    if token is not None:
        kwargs["token"] = token

    try:
        if spec.config_name is not None:
            return active_loader(spec.repo_id, spec.config_name, **kwargs)
        return active_loader(spec.repo_id, **kwargs)
    except Exception as exc:
        if _is_auth_or_gated_error(exc):
            raise PermissionError(
                f"Dataset {spec.repo_id!r} is gated or requires authentication. "
                f"Accept terms at https://huggingface.co/datasets/{spec.repo_id} "
                "and pass --hf-token / set HF_TOKEN."
            ) from exc
        raise


def _normalize_smoltalk2_turns(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for msg in messages:
        raw_role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if raw_role in {"tool", "tool_out", "observation"}:
            role = "tool_out"
        elif raw_role == "assistant":
            role = "assistant"
        else:
            role = "user"
        turns.append({"role": role, "content": content})
    return turns


def format_stage2_conversation(
    messages: Sequence[Mapping[str, Any]],
    *,
    include_eos: bool = True,
) -> str:
    """Format a Stage 2 chat or tool-trace trajectory into reserved Q&A delimiters."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "user":
            parts.append(f"{USER_TOKEN}{content}{END_TOKEN}")
        elif role == "tool_out":
            parts.append(f"{TOOL_OUT_OPEN_TOKEN}{content}{TOOL_OUT_CLOSE_TOKEN}")
        elif role == "assistant":
            parts.append(f"{ASSISTANT_TOKEN}{content}{END_TOKEN}")
        else:
            parts.append(f"{USER_TOKEN}{content}{END_TOKEN}")
    if include_eos:
        parts.append(EOS_TOKEN)
    return "".join(parts)


def _open_smoltalk2_rows(
    split_group: str,
    *,
    split: str | None = None,
    allow_non_english_or_think: bool = False,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[Mapping[str, Any]]:
    if split_group not in {"Mid", "SFT", "Preference"}:
        raise ValueError(f"Unsupported smoltalk2 split_group {split_group!r}.")
    token = _resolve_hf_token(hf_token)

    if split is not None and not allow_non_english_or_think:
        if not is_allowed_smoltalk2_split(split_group, split):
            raise ValueError(
                f"Split {split!r} under smoltalk2/{split_group} violates the English-only _no_think policy. "
                "Pass --allow-non-english-or-think to override."
            )

    if loader_fn is not None:
        default_split = (
            SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST[0]
            if split_group == "SFT"
            else (
                SMOLTALK2_PREFERENCE_ENGLISH_NO_THINK_SPLITS[0]
                if split_group == "Preference"
                else SMOLTALK2_MID_SPLITS[0]
            )
        )
        spec = CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name=split_group,
            split=split or default_split,
        )
        yield from iter(_open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn))
        return

    from datasets import get_dataset_split_names, load_dataset

    if split is not None:
        split_names: Sequence[str] = (split,)
    elif split_group == "SFT":
        available = set(get_dataset_split_names(SMOLTALK2_REPO, "SFT", token=token))
        split_names = tuple(s for s in SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST if s in available)
        if not split_names:
            raise RuntimeError("No allowlisted English _no_think SFT splits found in smoltalk2.")
    elif split_group == "Preference":
        split_names = SMOLTALK2_PREFERENCE_ENGLISH_NO_THINK_SPLITS
    else:
        available = get_dataset_split_names(SMOLTALK2_REPO, "Mid", token=token)
        split_names = tuple(s for s in SMOLTALK2_MID_SPLITS if s in available) or tuple(available)

    for split_name in split_names:
        kwargs: dict[str, Any] = {"split": split_name, "streaming": True}
        if token is not None:
            kwargs["token"] = token
        ds = load_dataset(SMOLTALK2_REPO, split_group, **kwargs)
        yield from iter(ds)


def build_stage1_21b_sources(
    *,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown", "sql", "javascript"),
    finemath_subsets: Sequence[str] = ("finemath-3plus",),
    max_chars: int = 50_000,
) -> tuple[CorpusSourceSpec, ...]:
    """Build 65/15/12/8 weighted Stage 1 (21B @ 2K) sources with inline scrubbers."""
    sources: list[CorpusSourceSpec] = [
        CorpusSourceSpec(
            repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
            weight=0.65,
            text_columns=("text", "content"),
            min_chars=150,
            max_chars=max_chars,
        ),
        CorpusSourceSpec(
            repo_id=FINEPHRASE_REPO,
            config_name="all",
            weight=0.15,
            text_columns=("text", "phrase", "content"),
            min_chars=150,
            max_chars=max_chars,
        ),
    ]
    if include_starcoder and starcoder_dirs:
        weight_map = dict(STAGE1_STARCODER_DEFAULT_WEIGHTS)
        if tuple(starcoder_dirs) == tuple(d for d, _w in STAGE1_STARCODER_DEFAULT_WEIGHTS):
            dir_weights = [(d, weight_map[d]) for d in starcoder_dirs]
        else:
            per_dir = 0.12 / len(starcoder_dirs)
            dir_weights = [(str(d), per_dir) for d in starcoder_dirs]
        for data_dir, code_weight in dir_weights:
            sources.append(
                CorpusSourceSpec(
                    repo_id=STARCODERDATA_REPO,
                    data_dir=str(data_dir),
                    weight=code_weight,
                    text_columns=("content", "text"),
                    gated=True,
                    is_code=True,
                    is_python=(str(data_dir).lower() == "python"),
                    min_chars=60,
                    max_chars=max_chars,
                )
            )
    if finemath_subsets:
        math_weight = 0.08 / max(1, len(finemath_subsets))
        for subset in finemath_subsets:
            sources.append(
                CorpusSourceSpec(
                    repo_id=FINEMATH_REPO,
                    config_name=str(subset),
                    weight=math_weight,
                    text_columns=("text", "content"),
                    min_chars=150,
                    max_chars=max_chars,
                )
            )
    return tuple(sources)


def build_stage2_4b_sources(
    *,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown"),
    smoltalk2_split: str | None = None,
    math_source: str = "finemath-4plus",
    code_source: str = "starcoderdata",
    max_mid_tokens: int = 3800,
) -> tuple[CorpusSourceSpec, ...]:
    """Build 35/25/20/20 weighted Stage 2 (4B @ 4K) sources avoiding Mid >3800-tok truncation."""
    sources: list[CorpusSourceSpec] = [
        # 35% FinePhrase (+ long 2K-4K English web/PDF replay via min_chars=150..24000)
        CorpusSourceSpec(
            repo_id=FINEPHRASE_REPO,
            config_name="all",
            weight=0.25,
            text_columns=("text", "phrase", "content"),
            min_chars=150,
            max_chars=24_000,
        ),
        CorpusSourceSpec(
            repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
            weight=0.10,
            text_columns=("text", "content"),
            min_chars=6_000,  # >= ~1.8K tokens genuine 2K-4K context signal
            max_chars=24_000,
        ),
    ]

    # 25% Math (FineMath-4plus or optional swallow-math-v2)
    if math_source in {"swallow_math_v2", SWALLOW_MATH_V2_REPO}:
        sources.append(
            CorpusSourceSpec(
                repo_id=SWALLOW_MATH_V2_REPO,
                config_name="swallow-math-v2-textbook",
                weight=0.25,
                text_columns=("text", "content"),
                min_chars=150,
                max_chars=24_000,
            )
        )
    else:
        sources.append(
            CorpusSourceSpec(
                repo_id=FINEMATH_REPO,
                config_name="finemath-4plus",
                weight=0.25,
                text_columns=("text", "content"),
                min_chars=150,
                max_chars=24_000,
            )
        )

    # 20% SmolTalk2 Mid strictly filtered to <= 3,800 tokens + long 2K-4K English FinePDFs fallback
    sources.append(
        CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name="Mid",
            split=smoltalk2_split or SMOLTALK2_MID_SPLITS[0],
            weight=0.12,
            text_columns=("messages", "turns", "text"),
            format_messages=True,
            max_mid_tokens=int(max_mid_tokens),
        )
    )
    sources.append(
        CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name="SFT",
            split=SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST[0],
            weight=0.08,
            text_columns=("messages", "turns", "text"),
            format_messages=True,
            max_mid_tokens=int(max_mid_tokens),
        )
    )

    # 20% Clean syntax-verified Code (StarCoderData or optional swallow-code-v2)
    if code_source in {"swallow_code_v2", SWALLOW_CODE_V2_REPO}:
        sources.append(
            CorpusSourceSpec(
                repo_id=SWALLOW_CODE_V2_REPO,
                config_name="stage4-llm-rewrite",
                weight=0.20,
                text_columns=("text", "content"),
                is_code=True,
                is_python=True,
                min_chars=60,
                max_chars=24_000,
            )
        )
    elif include_starcoder and starcoder_dirs:
        code_weight = 0.20 / len(starcoder_dirs)
        for data_dir in starcoder_dirs:
            sources.append(
                CorpusSourceSpec(
                    repo_id=STARCODERDATA_REPO,
                    data_dir=str(data_dir),
                    weight=code_weight,
                    text_columns=("content", "text"),
                    gated=True,
                    is_code=True,
                    is_python=(str(data_dir).lower() == "python"),
                    min_chars=60,
                    max_chars=24_000,
                )
            )
    return tuple(sources)


def _extract_and_filter_row(
    row: Mapping[str, Any],
    spec: CorpusSourceSpec,
    *,
    tokenizer: Any = None,
    enable_quality_filters: bool = True,
) -> str | None:
    if spec.format_messages:
        messages = row.get("messages") or row.get("turns")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            turns = _normalize_smoltalk2_turns(messages)
            formatted = format_stage2_conversation(turns, include_eos=True)
            if not formatted:
                return None
            if spec.max_mid_tokens is not None:
                if not filter_smoltalk2_mid_conversation(
                    turns,
                    formatted_text=formatted,
                    tokenizer=tokenizer,
                    max_tokens=spec.max_mid_tokens,
                ):
                    return None
            return formatted
        raw_txt = row.get("text")
        if raw_txt is None:
            return None
        formatted = f"{str(raw_txt).strip()}{EOS_TOKEN}"
        if spec.max_mid_tokens is not None and len(formatted) > spec.max_mid_tokens * 8:
            return None
        return formatted

    if row.get("is_generated") is True or row.get("is_vendor") is True:
        return None

    text: str | None = None
    for col in spec.text_columns:
        val = row.get(col)
        if val is not None:
            s = str(val).strip()
            if s:
                text = s
                break
    if not text:
        return None

    if not enable_quality_filters:
        return text

    raw_lang = row.get("language")
    raw_lang_str = str(raw_lang) if raw_lang is not None else None
    raw_lang_score = row.get("language_score")
    lang_score = float(raw_lang_score) if raw_lang_score is not None else None
    is_py = spec.is_python or is_python_source(spec.data_dir, language=raw_lang_str)
    return clean_and_filter_document(
        text,
        is_code=spec.is_code,
        is_python=is_py,
        min_chars=spec.min_chars,
        max_chars=spec.max_chars,
        drop_overlong=spec.drop_overlong,
        language=raw_lang_str,
        language_score=lang_score,
    )


def stream_weighted_corpus(
    sources: Sequence[CorpusSourceSpec],
    *,
    max_total_documents: int | None = 100_000,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    seed: int = 42,
    hf_token: str | None = None,
    tokenizer: Any = None,
    loader_fn: Callable[..., Any] | None = None,
    enable_quality_filters: bool = True,
    decontaminate_eval: bool = False,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
) -> Iterator[str]:
    """Stream weighted HF sources with missing-column checks, scrubbers, and cursor skipping."""
    active: list[tuple[CorpusSourceSpec, Iterator[Mapping[str, Any]]]] = []
    for spec in sources:
        if spec.weight <= 0:
            continue
        if (
            spec.repo_id == SMOLTALK2_REPO
            and loader_fn is None
            and spec.config_name in {"Mid", "SFT", "Preference"}
        ):
            ds_iter = _open_smoltalk2_rows(
                spec.config_name,
                split=None if spec.split == "train" else spec.split,
                hf_token=hf_token,
            )
            active.append((spec, ds_iter))
        else:
            ds = _open_streaming_dataset(spec, hf_token=hf_token, loader_fn=loader_fn)
            active.append((spec, iter(ds)))

    if not active:
        return

    eval_ngrams, exact_prompts = (
        build_eval_13gram_index(eval_path) if decontaminate_eval else (set(), set())
    )
    rng = random.Random(int(seed))
    emitted_total = 0
    seen_total = 0
    raw_consumed = 0
    missing_col_counts = [0] * len(active)
    emitted_per_source = [0] * len(active)

    while active:
        if max_total_documents is not None and emitted_total >= int(max_total_documents):
            break
        weights = [spec.weight for spec, _it in active]
        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        spec, it = active[idx]
        try:
            row = next(it)
        except StopIteration:
            active.pop(idx)
            missing_col_counts.pop(idx)
            emitted_per_source.pop(idx)
            continue

        raw_consumed += 1
        if on_raw_document_consumed is not None:
            on_raw_document_consumed(raw_consumed)
        if raw_consumed <= int(raw_skip_documents):
            continue

        if not isinstance(row, Mapping):
            continue
        if not any(col in row for col in spec.text_columns):
            missing_col_counts[idx] += 1
            if missing_col_counts[idx] >= 10 and emitted_per_source[idx] == 0:
                raise ValueError(
                    f"Dataset {spec.repo_id!r} rows contain none of expected columns "
                    f"{spec.text_columns}; observed keys: {sorted(row.keys())}."
                )
            continue

        text = _extract_and_filter_row(
            row,
            spec,
            tokenizer=tokenizer,
            enable_quality_filters=enable_quality_filters,
        )
        if not text:
            continue
        if decontaminate_eval and has_ngram_overlap(
            text, eval_ngrams, exact_prompts=exact_prompts
        ):
            continue

        missing_col_counts[idx] = 0
        emitted_per_source[idx] += 1
        seen_total += 1
        if on_document_seen is not None:
            on_document_seen(seen_total)
        if int(raw_skip_documents) == 0 and seen_total <= int(skip_documents):
            continue
        emitted_total += 1
        yield text


_WORKER_STATE: dict[str, Any] = {}


def _load_worker_fast_tokenizer(tokenizer_dir: str) -> Any:
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if tok_json.is_file():
        try:
            from tokenizers import Tokenizer

            return Tokenizer.from_file(str(tok_json))
        except Exception:
            pass
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_dir)


def _init_qna_worker(
    tokenizer_dir: str,
    specs: tuple[CorpusSourceSpec, ...],
    enable_quality_filters: bool,
    decontaminate_eval: bool,
    eval_path: str | None,
    eos_id: int,
) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    tok = _load_worker_fast_tokenizer(tokenizer_dir)
    eval_ngrams, exact_prompts = (
        build_eval_13gram_index(eval_path) if decontaminate_eval else (set(), set())
    )
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "tokenizer": tok,
            "specs": specs,
            "enable_quality_filters": bool(enable_quality_filters),
            "decontaminate_eval": bool(decontaminate_eval),
            "eval_ngrams": eval_ngrams,
            "exact_prompts": exact_prompts,
            "eos_id": int(eos_id),
        }
    )


def _batch_tokenize_texts(
    texts: list[str],
    tokenizer: Any,
    eos_id: int,
) -> list[list[int]]:
    if not texts:
        return []
    if hasattr(tokenizer, "encode_batch") and not callable(tokenizer):
        encoded_batch = tokenizer.encode_batch(texts, add_special_tokens=False)
        input_ids_batch = [enc.ids if hasattr(enc, "ids") else enc for enc in encoded_batch]
    elif callable(tokenizer):
        encoded = tokenizer(texts, add_special_tokens=False, truncation=False)
        input_ids_batch = encoded["input_ids"]
    else:
        input_ids_batch = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    docs: list[list[int]] = []
    for raw_ids in input_ids_batch:
        ids = list(raw_ids) if isinstance(raw_ids, list) else [int(t) for t in raw_ids]
        if not ids:
            continue
        if ids[-1] != eos_id:
            ids.append(eos_id)
        docs.append(ids)
    return docs


def _worker_scrub_and_tokenize_batch(
    payload: tuple[list[tuple[int, dict[str, Any], str, dict[str, Any] | None]], int],
) -> tuple[list[list[int]], list[tuple[str, dict[str, Any] | None]], int]:
    batch_items, batch_raw_end = payload
    tok = _WORKER_STATE["tokenizer"]
    specs: tuple[CorpusSourceSpec, ...] = _WORKER_STATE["specs"]
    enable_quality_filters: bool = _WORKER_STATE["enable_quality_filters"]
    decontaminate_eval: bool = _WORKER_STATE["decontaminate_eval"]
    eval_ngrams = _WORKER_STATE["eval_ngrams"]
    exact_prompts = _WORKER_STATE["exact_prompts"]
    eos_id: int = _WORKER_STATE["eos_id"]

    valid_texts: list[str] = []
    valid_meta: list[tuple[str, dict[str, Any] | None]] = []
    for spec_idx, row, skey, row_cursor in batch_items:
        text = _extract_and_filter_row(
            row,
            specs[spec_idx],
            tokenizer=tok,
            enable_quality_filters=enable_quality_filters,
        )
        if not text:
            continue
        if decontaminate_eval and has_ngram_overlap(
            text, eval_ngrams, exact_prompts=exact_prompts
        ):
            continue
        valid_texts.append(text)
        valid_meta.append((skey, row_cursor))

    if not valid_texts:
        return [], [], batch_raw_end

    if hasattr(tok, "encode_batch") and not callable(tok):
        encoded_batch = tok.encode_batch(valid_texts, add_special_tokens=False)
        input_ids_batch = [enc.ids if hasattr(enc, "ids") else enc for enc in encoded_batch]
    elif callable(tok):
        encoded = tok(valid_texts, add_special_tokens=False, truncation=False)
        input_ids_batch = encoded["input_ids"]
    else:
        input_ids_batch = [tok.encode(t, add_special_tokens=False) for t in valid_texts]

    token_docs: list[list[int]] = []
    kept_meta: list[tuple[str, dict[str, Any] | None]] = []
    for raw_ids, meta in zip(input_ids_batch, valid_meta):
        ids = list(raw_ids) if isinstance(raw_ids, list) else [int(t) for t in raw_ids]
        if not ids:
            continue
        if ids[-1] != eos_id:
            ids.append(eos_id)
        token_docs.append(ids)
        kept_meta.append(meta)
    return token_docs, kept_meta, batch_raw_end


def _source_key(spec: CorpusSourceSpec, idx: int) -> str:
    parts = [spec.repo_id]
    if spec.config_name:
        parts.append(spec.config_name)
    if spec.data_dir:
        parts.append(spec.data_dir)
    if spec.split and spec.split != "train":
        parts.append(spec.split)
    return f"{idx}:{'/'.join(parts)}"


def _iter_weighted_raw_batches(
    sources: Sequence[CorpusSourceSpec],
    *,
    batch_size: int = 1024,
    raw_skip_documents: int = 0,
    source_offsets: Mapping[str, int] | None = None,
    cursors: Mapping[str, Mapping[str, Any]] | None = None,
    prefetch_dir: str | Path | None = None,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    hf_api: Any = None,
) -> Iterator[tuple[list[tuple[int, dict[str, Any], str, dict[str, Any] | None]], int, dict[str, int]]]:
    """Concurrently prefetch each weighted Parquet source (O(1) resume) and yield raw batches."""
    token = _resolve_hf_token(hf_token)
    target_batch = max(1, int(batch_size))

    # Production O(1) ParquetFile + SingleFilePrefetcher path (when loader_fn is None)
    if loader_fn is None:
        pf_root = (
            Path(prefetch_dir).expanduser().resolve()
            if prefetch_dir is not None
            else Path(os.environ.get("TMPDIR", "/tmp")) / f"qna_prefetch_{os.getpid()}"
        )
        prefetcher = SingleFilePrefetcher(pf_root, token)
        readers: list[tuple[int, str, CorpusSourceSpec, QnaParquetDomainReader]] = []
        for spec_idx, spec in enumerate(sources):
            if spec.weight <= 0:
                continue
            skey = _source_key(spec, spec_idx)
            cur = (cursors or {}).get(skey)
            if cur and bool(cur.get("exhausted", False)):
                continue
            _rev, entries = discover_source_parquet_files(
                spec.repo_id,
                config_name=spec.config_name,
                data_dir=spec.data_dir,
                split=spec.split,
                token=token,
                local_files=spec.local_files,
                hf_api=hf_api,
            )
            if not entries:
                continue
            reader = QnaParquetDomainReader(
                source_key=skey,
                repo_id=spec.repo_id,
                files=entries,
                text_columns=spec.text_columns,
                format_messages=spec.format_messages,
                cursor=cur,
                batch_size=max(128, min(target_batch, 1024)),
                prefetcher=prefetcher,
            )
            if not reader.exhausted:
                readers.append((spec_idx, skey, spec, reader))

        if not readers:
            return

        stop_event = threading.Event()
        source_queues: list[queue.Queue[tuple[list[dict[str, Any]], list[dict[str, Any]]] | BaseException | None]] = [
            queue.Queue(maxsize=4) for _ in readers
        ]

        def _parquet_reader_loop(
            q_out: queue.Queue[tuple[list[dict[str, Any]], list[dict[str, Any]]] | BaseException | None],
            reader: QnaParquetDomainReader,
        ) -> None:
            try:
                while not stop_event.is_set():
                    nxt = reader.next_batch()
                    if nxt is None:
                        break
                    while not stop_event.is_set():
                        try:
                            q_out.put(nxt, timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                q_out.put(exc)
            finally:
                q_out.put(None)

        threads: list[threading.Thread] = []
        for (spec_idx, _skey, _spec, reader), q_out in zip(readers, source_queues):
            t = threading.Thread(
                target=_parquet_reader_loop,
                args=(q_out, reader),
                name=f"qna-pq-{spec_idx}",
                daemon=True,
            )
            t.start()
            threads.append(t)

        active: list[tuple[int, str, CorpusSourceSpec, queue.Queue[tuple[list[dict[str, Any]], list[dict[str, Any]]] | BaseException | None]]] = [
            (spec_idx, skey, spec, q_out)
            for (spec_idx, skey, spec, _r), q_out in zip(readers, source_queues)
        ]
        local_bufs: list[deque[tuple[dict[str, Any], dict[str, Any]]]] = [deque() for _ in active]
        rng = random.Random(int(seed))
        raw_consumed = int(raw_skip_documents)
        current_offsets = dict(source_offsets or {})
        missing_col_counts = [0] * len(active)
        valid_per_source = [0] * len(active)
        batch: list[tuple[int, dict[str, Any], str, dict[str, Any] | None]] = []

        try:
            while active:
                weights = [spec.weight for _idx, _k, spec, _q in active]
                pos = rng.choices(range(len(active)), weights=weights, k=1)[0]
                spec_idx, skey, spec, q_out = active[pos]

                while not local_bufs[pos]:
                    chunk = q_out.get()
                    if chunk is None:
                        active.pop(pos)
                        local_bufs.pop(pos)
                        missing_col_counts.pop(pos)
                        valid_per_source.pop(pos)
                        break
                    if isinstance(chunk, BaseException):
                        raise chunk
                    rows, r_cursors = chunk
                    local_bufs[pos].extend(zip(rows, r_cursors))
                else:
                    row, row_cursor = local_bufs[pos].popleft()
                    raw_consumed += 1
                    current_offsets[skey] = current_offsets.get(skey, 0) + 1
                    if not isinstance(row, Mapping):
                        continue
                    if not spec.format_messages and not any(col in row for col in spec.text_columns):
                        missing_col_counts[pos] += 1
                        if missing_col_counts[pos] >= 10 and valid_per_source[pos] == 0:
                            raise ValueError(
                                f"Dataset {spec.repo_id!r} rows contain none of expected columns "
                                f"{spec.text_columns}; observed keys: {sorted(row.keys())}."
                            )
                        continue

                    missing_col_counts[pos] = 0
                    valid_per_source[pos] += 1
                    batch.append((spec_idx, dict(row), skey, row_cursor))
                    if len(batch) >= target_batch:
                        yield batch, raw_consumed, dict(current_offsets)
                        batch = []

            if batch:
                yield batch, raw_consumed, dict(current_offsets)
        finally:
            stop_event.set()
            for q_out in source_queues:
                while not q_out.empty():
                    try:
                        q_out.get_nowait()
                    except queue.Empty:
                        break
            for t in threads:
                t.join(timeout=1.0)
        return

    # Mock / loader_fn path for offline unit tests
    opened: list[tuple[int, str, CorpusSourceSpec, Iterator[Mapping[str, Any]]]] = []
    for spec_idx, spec in enumerate(sources):
        if spec.weight <= 0:
            continue
        skey = _source_key(spec, spec_idx)
        ds = _open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn)
        opened.append((spec_idx, skey, spec, iter(ds)))

    if not opened:
        return

    stop_event = threading.Event()
    source_queues_m: list[queue.Queue[list[Any] | BaseException | None]] = [
        queue.Queue(maxsize=8) for _ in opened
    ]
    per_source_skip = {
        skey: int((source_offsets or {}).get(skey, 0)) for _idx, skey, _spec, _it in opened
    }
    has_per_source_offsets = any(v > 0 for v in per_source_skip.values())

    def _source_reader(
        q_out: queue.Queue[list[Any] | BaseException | None],
        it: Iterator[Mapping[str, Any]],
        skip_n: int,
    ) -> None:
        chunk_sz = 128
        buf: list[Any] = []
        skipped = 0
        try:
            for row in it:
                if stop_event.is_set():
                    break
                if skipped < skip_n:
                    skipped += 1
                    continue
                buf.append(row)
                if len(buf) >= chunk_sz:
                    while not stop_event.is_set():
                        try:
                            q_out.put(buf, timeout=0.2)
                            buf = []
                            break
                        except queue.Full:
                            continue
            if buf and not stop_event.is_set():
                while not stop_event.is_set():
                    try:
                        q_out.put(buf, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            q_out.put(exc)
        finally:
            q_out.put(None)

    threads_m: list[threading.Thread] = []
    for (spec_idx, skey, _spec, it), q_out in zip(opened, source_queues_m):
        t = threading.Thread(
            target=_source_reader,
            args=(q_out, it, per_source_skip[skey] if has_per_source_offsets else 0),
            name=f"qna-src-{spec_idx}",
            daemon=True,
        )
        t.start()
        threads_m.append(t)

    active_m: list[tuple[int, str, CorpusSourceSpec, queue.Queue[list[Any] | BaseException | None]]] = [
        (spec_idx, skey, spec, q_out)
        for (spec_idx, skey, spec, _it), q_out in zip(opened, source_queues_m)
    ]
    local_bufs_m: list[deque[Any]] = [deque() for _ in active_m]
    rng_m = random.Random(int(seed))
    raw_consumed_m = int(raw_skip_documents) if has_per_source_offsets else 0
    current_offsets_m = dict(per_source_skip)
    missing_col_counts_m = [0] * len(active_m)
    valid_per_source_m = [0] * len(active_m)
    batch_m: list[tuple[int, dict[str, Any], str, dict[str, Any] | None]] = []

    try:
        while active_m:
            weights = [spec.weight for _idx, _k, spec, _q in active_m]
            pos = rng_m.choices(range(len(active_m)), weights=weights, k=1)[0]
            spec_idx, skey, spec, q_out = active_m[pos]

            while not local_bufs_m[pos]:
                chunk = q_out.get()
                if chunk is None:
                    active_m.pop(pos)
                    local_bufs_m.pop(pos)
                    missing_col_counts_m.pop(pos)
                    valid_per_source_m.pop(pos)
                    break
                if isinstance(chunk, BaseException):
                    raise chunk
                local_bufs_m[pos].extend(chunk)
            else:
                row = local_bufs_m[pos].popleft()
                raw_consumed_m += 1
                current_offsets_m[skey] = current_offsets_m.get(skey, 0) + 1
                if not has_per_source_offsets and raw_consumed_m <= int(raw_skip_documents):
                    continue
                if not isinstance(row, Mapping):
                    continue
                if not spec.format_messages and not any(col in row for col in spec.text_columns):
                    missing_col_counts_m[pos] += 1
                    if missing_col_counts_m[pos] >= 10 and valid_per_source_m[pos] == 0:
                        raise ValueError(
                            f"Dataset {spec.repo_id!r} rows contain none of expected columns "
                            f"{spec.text_columns}; observed keys: {sorted(row.keys())}."
                        )
                    continue

                missing_col_counts_m[pos] = 0
                valid_per_source_m[pos] += 1
                batch_m.append((spec_idx, dict(row), skey, None))
                if len(batch_m) >= target_batch:
                    yield batch_m, raw_consumed_m, dict(current_offsets_m)
                    batch_m = []

        if batch_m:
            yield batch_m, raw_consumed_m, dict(current_offsets_m)
    finally:
        stop_event.set()
        for q_out in source_queues_m:
            while not q_out.empty():
                try:
                    q_out.get_nowait()
                except queue.Empty:
                    break
        for t in threads_m:
            t.join(timeout=1.0)


def stream_tokenized_documents_parallel(
    sources: Sequence[CorpusSourceSpec],
    *,
    tokenizer: Any,
    tokenizer_dir: str | Path | None,
    eos_id: int,
    workers: int = 1,
    doc_batch_size: int = 1024,
    max_total_documents: int | None = None,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    source_offsets: Mapping[str, int] | None = None,
    cursors: Mapping[str, Mapping[str, Any]] | None = None,
    prefetch_dir: str | Path | None = None,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    hf_api: Any = None,
    enable_quality_filters: bool = True,
    decontaminate_eval: bool = False,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
    on_source_offsets: Callable[[dict[str, int]], None] | None = None,
    on_doc_cursor: Callable[[str, dict[str, Any], int], None] | None = None,
) -> Iterator[list[int]]:
    """Prefetch HF Parquet batches asynchronously, scrub/tokenize across workers, and yield token docs."""
    specs = tuple(sources)
    if not specs:
        return

    prefetch_q: queue.Queue[
        tuple[list[tuple[int, dict[str, Any], str, dict[str, Any] | None]], int, dict[str, int]]
        | BaseException
        | None
    ] = queue.Queue(maxsize=max(8, int(workers) * 3))
    stop_event = threading.Event()

    def _prefetch_loop() -> None:
        try:
            for item in _iter_weighted_raw_batches(
                specs,
                batch_size=doc_batch_size,
                raw_skip_documents=raw_skip_documents,
                source_offsets=source_offsets,
                cursors=cursors,
                prefetch_dir=prefetch_dir,
                seed=seed,
                hf_token=hf_token,
                loader_fn=loader_fn,
                hf_api=hf_api,
            ):
                if stop_event.is_set():
                    break
                while not stop_event.is_set():
                    try:
                        prefetch_q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            prefetch_q.put(exc)
        finally:
            prefetch_q.put(None)

    prefetch_thread = threading.Thread(target=_prefetch_loop, name="qna-stream-prefetch", daemon=True)
    prefetch_thread.start()

    def _next_prefetched() -> (
        tuple[list[tuple[int, dict[str, Any], str, dict[str, Any] | None]], int, dict[str, int]] | None
    ):
        item = prefetch_q.get()
        if item is None:
            return None
        if isinstance(item, BaseException):
            raise item
        return item

    seen_total = 0
    emitted_total = 0
    use_pool = int(workers) > 1 and tokenizer_dir is not None and Path(tokenizer_dir).is_dir()

    try:
        if use_pool:
            max_inflight = max(4, int(workers) * 3)
            with ProcessPoolExecutor(
                max_workers=int(workers),
                initializer=_init_qna_worker,
                initargs=(
                    str(Path(tokenizer_dir).expanduser().resolve()),
                    specs,
                    bool(enable_quality_filters),
                    bool(decontaminate_eval),
                    str(eval_path) if eval_path is not None else None,
                    int(eos_id),
                ),
            ) as executor:
                inflight: deque[tuple[Any, dict[str, int]]] = deque()
                eof = False
                while not eof or inflight:
                    while not eof and len(inflight) < max_inflight:
                        nxt = _next_prefetched()
                        if nxt is None:
                            eof = True
                            break
                        b_items, b_raw_end, b_offsets = nxt
                        inflight.append(
                            (executor.submit(_worker_scrub_and_tokenize_batch, (b_items, b_raw_end)), b_offsets)
                        )
                    if not inflight:
                        break
                    fut, batch_offsets = inflight.popleft()
                    token_docs, kept_meta, batch_raw_end = fut.result()
                    if on_raw_document_consumed is not None:
                        on_raw_document_consumed(batch_raw_end)
                    if on_source_offsets is not None:
                        on_source_offsets(batch_offsets)
                    for doc_ids, (skey, row_cursor) in zip(token_docs, kept_meta):
                        seen_total += 1
                        if on_document_seen is not None:
                            on_document_seen(seen_total)
                        if on_doc_cursor is not None and row_cursor is not None:
                            on_doc_cursor(skey, row_cursor, len(doc_ids))
                        if int(raw_skip_documents) == 0 and seen_total <= int(skip_documents):
                            continue
                        emitted_total += 1
                        yield doc_ids
                        if max_total_documents is not None and emitted_total >= int(max_total_documents):
                            return
        else:
            eval_ngrams, exact_prompts = (
                build_eval_13gram_index(eval_path) if decontaminate_eval else (set(), set())
            )
            while True:
                nxt = _next_prefetched()
                if nxt is None:
                    break
                batch_items, batch_raw_end, batch_offsets = nxt
                valid_texts: list[str] = []
                valid_meta: list[tuple[str, dict[str, Any] | None]] = []
                for spec_idx, row, skey, row_cursor in batch_items:
                    text = _extract_and_filter_row(
                        row,
                        specs[spec_idx],
                        tokenizer=tokenizer,
                        enable_quality_filters=enable_quality_filters,
                    )
                    if not text:
                        continue
                    if decontaminate_eval and has_ngram_overlap(
                        text, eval_ngrams, exact_prompts=exact_prompts
                    ):
                        continue
                    valid_texts.append(text)
                    valid_meta.append((skey, row_cursor))
                token_docs = _batch_tokenize_texts(valid_texts, tokenizer, eos_id)
                if on_raw_document_consumed is not None:
                    on_raw_document_consumed(batch_raw_end)
                if on_source_offsets is not None:
                    on_source_offsets(batch_offsets)
                for doc_ids, (skey, row_cursor) in zip(token_docs, valid_meta):
                    seen_total += 1
                    if on_document_seen is not None:
                        on_document_seen(seen_total)
                    if on_doc_cursor is not None and row_cursor is not None:
                        on_doc_cursor(skey, row_cursor, len(doc_ids))
                    if int(raw_skip_documents) == 0 and seen_total <= int(skip_documents):
                        continue
                    emitted_total += 1
                    yield doc_ids
                    if max_total_documents is not None and emitted_total >= int(max_total_documents):
                        return
    finally:
        stop_event.set()
        while not prefetch_q.empty():
            try:
                prefetch_q.get_nowait()
            except queue.Empty:
                break
        prefetch_thread.join(timeout=2.0)


def build_builtin_stage2_traces() -> list[list[dict[str, str]]]:
    """Synthetic Stage 2 tool-delimiter seed traces matching TrainLM."""
    return [
        [
            {"role": "user", "content": "Explain why HTTP 429 happens."},
            {
                "role": "assistant",
                "content": "HTTP 429 Too Many Requests means a client exceeded a server rate limit within a given time window.",
            },
        ],
        [
            {"role": "user", "content": "How many r's are in strawberry?"},
            {
                "role": "assistant",
                "content": f'{PYTHON_OPEN_TOKEN}print("strawberry".lower().count("r")){PYTHON_CLOSE_TOKEN}',
            },
            {"role": "tool_out", "content": "3"},
            {"role": "assistant", "content": "There are 3 occurrences of 'r' in strawberry."},
        ],
        [
            {"role": "user", "content": "What is the boiling point of ethanol in Celsius?"},
            {
                "role": "assistant",
                "content": f"{SEARCH_OPEN_TOKEN}boiling point of ethanol Celsius{SEARCH_CLOSE_TOKEN}",
            },
            {
                "role": "tool_out",
                "content": "[1] Chemistry Reference: Ethanol boils at 78.37 C at standard pressure.",
            },
            {
                "role": "assistant",
                "content": "Ethanol boils at 78.37 degrees Celsius at standard atmospheric pressure.",
            },
        ],
    ]


def build_stage3_tool_and_abstention_trajectories(
    *,
    target_count: int = 64,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    seed: int = 42,
) -> list[list[dict[str, str]]]:
    """Build Stage 3 multi-turn trajectories covering direct_chat, web_search, python_exec, and abstention."""
    eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path) if decontaminate else (set(), set())
    pool: list[list[dict[str, str]]] = [
        [
            {"role": "user", "content": "Summarize the purpose of RMSNorm in transformers."},
            {
                "role": "assistant",
                "content": "RMSNorm normalizes activations by their root mean square without subtracting the mean, keeping scaling stable with less overhead than LayerNorm.",
            },
        ],
        [
            {"role": "user", "content": "Count the number of 'r' letters in 'strawberry'."},
            {
                "role": "assistant",
                "content": f'{PYTHON_OPEN_TOKEN}print("strawberry".lower().count("r")){PYTHON_CLOSE_TOKEN}',
            },
            {"role": "tool_out", "content": "3"},
            {"role": "assistant", "content": "The word 'strawberry' contains 3 'r' letters."},
        ],
        [
            {"role": "user", "content": "What is the melting point of gallium in Celsius?"},
            {
                "role": "assistant",
                "content": f"{SEARCH_OPEN_TOKEN}melting point gallium Celsius{SEARCH_CLOSE_TOKEN}",
            },
            {
                "role": "tool_out",
                "content": "[1] Chemistry Tables: Gallium melts at 29.76 degrees Celsius at standard pressure.",
            },
            {"role": "assistant", "content": "Gallium melts at 29.76 degrees Celsius at standard atmospheric pressure."},
        ],
        [
            {"role": "user", "content": "What was Northwind Robotics total Q2 2025 headcount?"},
            {
                "role": "assistant",
                "content": f"{SEARCH_OPEN_TOKEN}Northwind Robotics Q2 2025 headcount{SEARCH_CLOSE_TOKEN}",
            },
            {
                "role": "tool_out",
                "content": "[1] Northwind Profile: Northwind Robotics manufactures warehouse conveyors in Seattle and launched its Series A in 2021.",
            },
            {
                "role": "assistant",
                "content": "I cannot determine Northwind Robotics' Q2 2025 headcount because the retrieved snippets do not provide employee figures.",
            },
        ],
    ]
    clean_pool = [
        turns
        for turns in pool
        if not (decontaminate and has_ngram_overlap(" ".join(t["content"] for t in turns), eval_ngrams, exact_prompts=exact_prompts))
    ]
    if not clean_pool or target_count <= 0:
        return []
    rng = random.Random(int(seed))
    ordered = list(clean_pool)
    rng.shuffle(ordered)
    return [[dict(t) for t in ordered[idx % len(ordered)]] for idx in range(int(target_count))]


def encode_sft_trajectory(
    turns: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 4096,
    include_document_eos: bool = True,
    skip_if_exceeds_max_length: bool = True,
) -> dict[str, list[int]] | None:
    """Encode Stage 3 SFT trajectory with strict TokenSidecar loss_mask invariants."""
    vocab = tokenizer.get_vocab()
    for tok in REQUIRED_TOOL_TOKENS:
        if tok not in vocab:
            raise ValueError(f"Tokenizer missing required special token {tok!r}.")

    user_id = int(vocab[USER_TOKEN])
    assistant_id = int(vocab[ASSISTANT_TOKEN])
    tool_open_id = int(vocab[TOOL_OUT_OPEN_TOKEN])
    tool_close_id = int(vocab[TOOL_OUT_CLOSE_TOKEN])
    end_id = int(vocab[END_TOKEN])
    eos_id = int(tokenizer.eos_token_id)

    input_ids: list[int] = []
    target_ids: list[int] = []
    loss_mask: list[int] = []

    def _append_masked(tokens: Sequence[int], supervise: bool) -> None:
        if supervise:
            for tid in tokens:
                v = int(tid)
                input_ids.append(v)
                target_ids.append(v)
                loss_mask.append(1)
        else:
            for tid in tokens:
                input_ids.append(int(tid))
                target_ids.append(-100)
                loss_mask.append(0)

    prev_role: str | None = None
    for idx, turn in enumerate(turns):
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", ""))
        if role == "user":
            _append_masked([user_id], False)
            _append_masked(tokenizer.encode(content, add_special_tokens=False), False)
            _append_masked([end_id], False)
        elif role == "tool_out":
            _append_masked([tool_open_id], False)
            _append_masked(tokenizer.encode(content, add_special_tokens=False), False)
            _append_masked([tool_close_id], False)
        elif role == "assistant":
            if prev_role != "tool_out":
                _append_masked([assistant_id], False)
            body_ids = [int(t) for t in tokenizer.encode(content, add_special_tokens=False)]
            _append_masked(body_ids, True)
            next_role = str(turns[idx + 1].get("role", "")).strip().lower() if idx + 1 < len(turns) else None
            explicit_end = turn.get("end")
            should_end = bool(explicit_end) if explicit_end is not None else (next_role != "tool_out")
            if should_end and (not body_ids or body_ids[-1] != end_id):
                _append_masked([end_id], True)
        else:
            raise ValueError(f"Unsupported SFT turn role {role!r}.")
        prev_role = role

    if include_document_eos:
        _append_masked([eos_id], prev_role == "assistant")

    if len(input_ids) > max_length:
        if skip_if_exceeds_max_length:
            return None
        input_ids = input_ids[:max_length]
        target_ids = target_ids[:max_length]
        loss_mask = loss_mask[:max_length]
    if not input_ids or sum(loss_mask[1:]) == 0:
        return None
    return {"input_ids": input_ids, "target_ids": target_ids, "loss_mask": loss_mask}


def stream_smoltalk2_sft_trajectories(
    *,
    split: str | None = None,
    max_examples: int = 50_000,
    max_tokens: int = 4096,
    allow_non_english_or_think: bool = False,
    include_builtin_seed: bool = True,
    tool_mix_ratio: float = 0.15,
    tokenizer: Any = None,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Stream English-only _no_think Stage 3 trajectories from smoltalk2 interleaved with tool traces."""
    tool_pool = (
        build_stage3_tool_and_abstention_trajectories(
            target_count=64, eval_path=eval_path, decontaminate=True
        )
        if include_builtin_seed
        else []
    )
    mix_interval = (
        max(1, int(round((1.0 - float(tool_mix_ratio)) / float(tool_mix_ratio))))
        if include_builtin_seed and tool_pool and float(tool_mix_ratio) > 0.0
        else None
    )
    tool_idx = 0

    emitted = 0
    for row in _open_smoltalk2_rows(
        "SFT",
        split=split,
        allow_non_english_or_think=allow_non_english_or_think,
        hf_token=hf_token,
        loader_fn=loader_fn,
    ):
        if not isinstance(row, Mapping):
            continue
        messages = row.get("messages") or row.get("turns")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            continue
        turns = _normalize_smoltalk2_turns(messages)
        filtered = filter_smoltalk2_sft_trajectory(
            turns,
            tokenizer=tokenizer,
            max_tokens=max_tokens,
            reject_think_tags=not allow_non_english_or_think,
        )
        if filtered is None:
            continue
        yield filtered
        emitted += 1
        if mix_interval is not None and (emitted % mix_interval) == 0:
            yield [dict(t) for t in tool_pool[tool_idx % len(tool_pool)]]
            tool_idx += 1
        if emitted >= max_examples:
            break


def build_grounded_tool_preference_pairs(
    *,
    target_count: int = 40,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build decontaminated Stage 4 preference contrast pairs (grounded/abstention vs hallucinated)."""
    base_pairs: list[dict[str, Any]] = [
        {
            "prompt": "Count how many r letters are in strawberry.",
            "chosen": [
                {"role": "assistant", "content": '<|python|>print("strawberry".lower().count("r"))</|python|>'},
                {"role": "tool_out", "content": "3"},
                {"role": "assistant", "content": "There are 3 occurrences of r in strawberry."},
            ],
            "rejected": "There are 2 occurrences of r in strawberry.",
        },
        {
            "prompt": "What was Acme Photonics Q4 2025 revenue?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>Acme Photonics Q4 2025 revenue</|search|>"},
                {"role": "tool_out", "content": "Acme Photonics builds optical transceivers in Austin."},
                {
                    "role": "assistant",
                    "content": "I cannot determine the Q4 2025 revenue because it is not provided in the retrieved results.",
                },
            ],
            "rejected": "Acme Photonics reported $14 million in Q4 2025 revenue.",
        },
        {
            "prompt": "What is the melting point of gallium in Celsius?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>melting point gallium Celsius</|search|>"},
                {"role": "tool_out", "content": "[1] Gallium melts at 29.76 degrees Celsius at standard pressure."},
                {"role": "assistant", "content": "Gallium melts at 29.76 degrees Celsius at standard pressure."},
            ],
            "rejected": "Gallium melts at roughly 65 degrees Celsius.",
        },
        {
            "prompt": "How many daily active users did Vespera Cloud record in January 2026?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>Vespera Cloud January 2026 daily active users</|search|>"},
                {"role": "tool_out", "content": "[1] Vespera Cloud provides object storage across three European availability zones."},
                {
                    "role": "assistant",
                    "content": "I cannot confirm Vespera Cloud's January 2026 daily active user count because the retrieved results contain no usage figures.",
                },
            ],
            "rejected": "Vespera Cloud averaged 1.8 million daily active users in January 2026.",
        },
    ]
    cleaned = deduplicate_and_decontaminate_preferences(
        base_pairs, eval_path=eval_path, decontaminate=decontaminate, deduplicate_prompts=True
    )
    if not cleaned or target_count <= len(cleaned):
        return cleaned[: max(0, int(target_count))]
    rng = random.Random(int(seed))
    expanded = [dict(cleaned[idx % len(cleaned)]) for idx in range(int(target_count))]
    rng.shuffle(expanded)
    return expanded


def stream_smoltalk2_preferences(
    *,
    split: str | None = None,
    max_examples: int = 50_000,
    allow_non_english_or_think: bool = False,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream Stage 4 preference pairs from smoltalk2 ('Preference') English _no_think split."""
    emitted = 0
    for row in _open_smoltalk2_rows(
        "Preference",
        split=split,
        allow_non_english_or_think=allow_non_english_or_think,
        hf_token=hf_token,
        loader_fn=loader_fn,
    ):
        if not isinstance(row, Mapping):
            continue
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        prompt = row.get("prompt") if row.get("prompt") is not None else row.get("messages", "")
        if chosen is None or rejected is None:
            continue
        yield {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        emitted += 1
        if emitted >= max_examples:
            break


def export_grpo_prompts_jsonl(
    output_path: str | Path,
    *,
    max_prompts: int = 80,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    seed: int = 42,
) -> Path:
    """Export disjoint verifiable 4-behavior GRPO prompts scrubbed against eval benchmarks."""
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path) if eval_path else (set(), set())

    candidates: list[dict[str, Any]] = []
    for word, letter, expected in (
        ("observatory", "r", 2),
        ("parallelism", "l", 3),
        ("calibration", "a", 2),
        ("compression", "s", 2),
    ):
        candidates.append(
            {
                "category": "python_exec",
                "prompt": f"Use Python to count how many '{letter}' characters appear in '{word}'.",
                "expected_substrings": [str(expected)],
                "required_tool": "python",
            }
        )
    for topic, fact in (
        ("What is the boiling point of acetone in Celsius?", "56.05"),
        ("Which element has atomic number 79?", "Gold"),
    ):
        candidates.append(
            {
                "category": "web_search",
                "prompt": topic,
                "expected_substrings": [fact],
                "required_tool": "search",
            }
        )
    candidates.append(
        {
            "category": "abstention",
            "prompt": "What was Solaris Dynamics private Q1 2026 operating margin?",
            "abstention_required": True,
            "required_tool": "search",
        }
    )

    clean = [
        item
        for item in candidates
        if not has_ngram_overlap(item["prompt"], eval_ngrams, exact_prompts=exact_prompts)
    ]
    rng = random.Random(int(seed))
    rng.shuffle(clean)
    selected = clean[: int(max_prompts)]
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as fh:
        for item in selected:
            fh.write(json.dumps(item) + "\n")
    os.replace(tmp, target)
    return target


def _pull_hf_tokenizer(
    repo_id: str,
    *,
    subpath: str = "tokenizer_32k",
    target_dir: Path,
    hf_token: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    enable_hf_xet()
    target_dir = target_dir.expanduser().resolve()
    prefix = subpath.strip("/")
    if (target_dir / "tokenizer.json").is_file():
        return target_dir
    if prefix and (target_dir / prefix / "tokenizer.json").is_file():
        return target_dir / prefix

    target_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = target_dir / ".hf_cache"
    allow_patterns = [f"{prefix}/*"] if prefix else None
    token = _resolve_hf_token(hf_token)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target_dir),
            cache_dir=str(cache_dir),
            allow_patterns=allow_patterns,
            token=token,
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    resolved = target_dir / prefix if prefix and (target_dir / prefix).is_dir() else target_dir
    if not (resolved / "tokenizer.json").is_file():
        raise FileNotFoundError(
            f"Pulled {repo_id!r} ({subpath!r}) into {target_dir}, but tokenizer.json was not found."
        )
    return resolved


def _load_qna_tokenizer(tokenizer_dir: str | Path) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    vocab = tok.get_vocab()
    missing = [t for t in REQUIRED_TOOL_TOKENS if t not in vocab]
    if missing:
        raise ValueError(f"Tokenizer at {tokenizer_dir} missing required Q&A tokens: {missing}")
    return tok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare TrainLM Q&A Stage 1-4 shards and JSONL datasets."
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=("stage1", "stage2", "stage3", "stage4", "grpo"),
    )
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--tokenizer-hf-repo", default=None)
    parser.add_argument("--tokenizer-hf-subpath", default="tokenizer_32k")
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--token-dtype", default="uint16", choices=("uint16", "uint32"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--shard-prefix", default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-docs-per-source", type=int, default=None)
    parser.add_argument("--max-conversations", type=int, default=50_000)
    parser.add_argument("--max-mid-tokens", type=int, default=3800)
    parser.add_argument("--max-sft-tokens", type=int, default=4096)
    parser.add_argument("--allow-sft-truncation", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--doc-batch-size", type=int, default=1024)
    parser.add_argument(
        "--math-source",
        "--stage2-math-source",
        dest="math_source",
        default="finemath-4plus",
        choices=("finemath-4plus", "finemath4", "swallow_math_v2", "tokyotech-llm/swallow-math-v2"),
    )
    parser.add_argument(
        "--code-source",
        "--stage2-code-source",
        dest="code_source",
        default="starcoderdata",
        choices=("starcoderdata", "swallow_code_v2", "tokyotech-llm/swallow-code-v2"),
    )
    parser.add_argument("--smoltalk2-split", default=None)
    parser.add_argument("--use-smoltalk2-sft", action="store_true")
    parser.add_argument("--use-smoltalk2-preference", action="store_true")
    parser.add_argument("--allow-non-english-or-think", action="store_true")
    parser.add_argument("--tool-mix-ratio", type=float, default=0.15)
    parser.add_argument("--no-starcoder", action="store_true")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--enable-quality-filters", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--decontaminate-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dedup-prompts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-benchmark", default=str(DEFAULT_EVAL_BENCHMARK_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--flush-every-shards", type=int, default=None)
    parser.add_argument("--flush-interval-seconds", type=float, default=300.0)
    parser.add_argument("--start-shard-idx", type=int, default=0)
    parser.add_argument("--hf-upload-repo", default=None)
    parser.add_argument("--hf-path-prefix", default=None)
    parser.add_argument("--hf-private", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compress", default="none", choices=("none", "zstd"))
    parser.add_argument("--zstd-level", type=int, default=3)
    parser.add_argument("--cursor-file", default=None)
    parser.add_argument("--resume-from-hf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--no-prune-local", action="store_true")
    parser.add_argument("--pull-shards-repo", default=None)
    parser.add_argument("--pull-path-prefix", default=None)
    parser.add_argument("--keep-compressed", action="store_true")
    parser.add_argument("--preference-out", default=None)
    parser.add_argument("--grpo-out", default=None)
    parser.add_argument("--max-grpo-prompts", type=int, default=80)
    parser.add_argument("--log-interval-seconds", type=float, default=15.0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _fmt_count(val: float) -> str:
    if val >= 1e9:
        return f"{val / 1e9:.2f}B"
    if val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if val >= 1e3:
        return f"{val / 1e3:.1f}k"
    return f"{int(val)}"


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds > 1e8:
        return "n/a"
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class _QnaProgressReporter:
    """Compact smol_*-style periodic + per-shard progress reporter."""

    def __init__(
        self,
        *,
        stage: str,
        prev_tokens: int,
        target_tokens: int | None,
        log_interval_seconds: float = 15.0,
        uploader: AsyncShardBatchUploader | None = None,
    ) -> None:
        self.stage = stage
        self.prev_tokens = int(prev_tokens)
        self.target_tokens = int(target_tokens) if target_tokens is not None else None
        self.log_interval = max(0.5, float(log_interval_seconds))
        self.uploader = uploader
        self.start_t = time.monotonic()
        self.last_t = self.start_t
        self.last_tokens = 0

    def format_line(self, run_tokens: int, run_docs: int, shards_packed: int) -> str:
        now = time.monotonic()
        elapsed = max(1e-6, now - self.start_t)
        dt = max(1e-6, now - self.last_t)
        inst_tok_s = (run_tokens - self.last_tokens) / dt
        avg_tok_s = run_tokens / elapsed
        docs_s = run_docs / elapsed
        self.last_t = now
        self.last_tokens = run_tokens

        cum_tokens = self.prev_tokens + run_tokens
        if self.target_tokens and self.target_tokens > 0:
            pct = min(100.0, 100.0 * cum_tokens / self.target_tokens)
            tok_part = f"{_fmt_count(cum_tokens)}/{_fmt_count(self.target_tokens)} ({pct:.1f}%)"
            rem = max(0, self.target_tokens - cum_tokens)
            eta = _fmt_eta(rem / avg_tok_s) if avg_tok_s > 0 else "n/a"
        else:
            tok_part = _fmt_count(cum_tokens)
            eta = "n/a"

        if self.uploader is not None:
            queued, committed = self.uploader.stats()
            shard_part = f"{shards_packed}/{committed} (q={queued})"
        else:
            shard_part = f"{shards_packed}"

        return (
            f"[qna:{self.stage}] tokens={tok_part} | "
            f"inst={_fmt_count(inst_tok_s)} tok/s | avg={_fmt_count(avg_tok_s)} tok/s | "
            f"{_fmt_count(docs_s)} docs/s | shards={shard_part} | eta={eta}"
        )

    def on_progress(self, run_tokens: int, run_docs: int, shards_packed: int, shard_flushed: bool) -> None:
        now = time.monotonic()
        if shard_flushed or (now - self.last_t) >= self.log_interval:
            print(self.format_line(run_tokens, run_docs, shards_packed), flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_quiet_logging(verbose=args.verbose)
    enable_hf_xet()

    if args.pull_shards_repo is not None:
        res = pull_and_decompress_shards(
            args.pull_shards_repo,
            args.output_dir,
            path_prefix=args.pull_path_prefix,
            hf_token=args.hf_token,
            remove_compressed=not args.keep_compressed,
        )
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if not args.stage:
        raise ValueError("--stage is required unless --pull-shards-repo is specified.")

    if args.stage == "grpo":
        target = (
            Path(args.grpo_out).expanduser().resolve()
            if args.grpo_out is not None
            else Path(args.output_dir).expanduser().resolve() / "grpo_prompts.jsonl"
        )
        out = export_grpo_prompts_jsonl(
            target,
            max_prompts=4 if args.dry_run else int(args.max_grpo_prompts),
            eval_path=args.eval_benchmark if args.decontaminate_eval else None,
            seed=args.seed,
        )
        print(f"[qna-data:grpo] wrote -> {out}", flush=True)
        return 0

    if args.stage == "stage4":
        target = (
            Path(args.preference_out).expanduser().resolve()
            if args.preference_out is not None
            else Path(args.output_dir).expanduser().resolve() / "stage4_preferences.jsonl"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        pairs = build_grounded_tool_preference_pairs(
            target_count=6 if args.dry_run else 40,
            eval_path=args.eval_benchmark,
            decontaminate=args.decontaminate_eval,
            seed=args.seed,
        )
        if not args.dry_run and args.use_smoltalk2_preference:
            pairs = pairs + list(
                stream_smoltalk2_preferences(
                    split=args.smoltalk2_split,
                    max_examples=args.max_conversations,
                    allow_non_english_or_think=args.allow_non_english_or_think,
                    hf_token=args.hf_token,
                )
            )
            pairs = deduplicate_and_decontaminate_preferences(
                pairs,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
                deduplicate_prompts=args.dedup_prompts,
            )
        tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as fh:
            for item in pairs:
                fh.write(json.dumps(item) + "\n")
        os.replace(tmp, target)
        print(f"[qna-data:stage4] pairs={len(pairs)} -> {target}", flush=True)
        return 0

    resolved_tok_dir: Path | None = None
    if args.tokenizer_dir is not None:
        cand = Path(args.tokenizer_dir).expanduser().resolve()
        if cand.is_dir() or args.tokenizer_hf_repo is None:
            resolved_tok_dir = cand
        else:
            resolved_tok_dir = _pull_hf_tokenizer(
                args.tokenizer_hf_repo,
                subpath=args.tokenizer_hf_subpath,
                target_dir=cand,
                hf_token=args.hf_token,
            )
    elif args.tokenizer_hf_repo is not None:
        resolved_tok_dir = _pull_hf_tokenizer(
            args.tokenizer_hf_repo,
            subpath=args.tokenizer_hf_subpath,
            target_dir=Path(args.output_dir).expanduser().resolve() / ".qna_tokenizer",
            hf_token=args.hf_token,
        )
    else:
        raise ValueError("Either --tokenizer-dir or --tokenizer-hf-repo is required for stage1/stage2/stage3.")

    tokenizer = _load_qna_tokenizer(resolved_tok_dir)
    vocab_size = int(args.vocab_size if args.vocab_size is not None else len(tokenizer))
    if args.token_dtype == "uint16" and vocab_size > 65_536:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 max (65536); pass --token-dtype uint32.")
    workers = 1 if args.dry_run else int(args.workers if args.workers is not None else default_worker_count())
    doc_batch_size = max(1, int(args.doc_batch_size))
    effective_flush_every = (
        args.flush_every_shards
        if args.flush_every_shards is not None
        else ((4 if args.stage == "stage3" else 8) if args.hf_upload_repo else None)
    )
    effective_flush_interval = (
        float(args.flush_interval_seconds)
        if args.flush_interval_seconds and float(args.flush_interval_seconds) > 0
        else None
    )

    cursor_path = (
        Path(args.cursor_file).expanduser().resolve()
        if args.cursor_file is not None
        else (
            Path(args.output_dir).expanduser().resolve() / "pack_cursor.json"
            if (effective_flush_every is not None or args.hf_upload_repo is not None)
            else None
        )
    )
    remote_cursor_path = default_remote_cursor_path(args.hf_path_prefix, args.stage)
    cursor: dict[str, Any] = {
        "next_shard_index": 0,
        "total_tokens": 0,
        "total_documents": 0,
        "seen_documents": 0,
        "raw_documents_consumed": 0,
        "source_offsets": {},
        "cursors": {},
        "committed_shards": [],
    }
    if not args.fresh_start:
        if cursor_path is not None and cursor_path.is_file():
            cursor.update(load_pack_cursor(cursor_path))
        if args.hf_upload_repo and args.resume_from_hf and not args.dry_run:
            hf_state = load_hf_resume_state(
                args.hf_upload_repo,
                path_prefix=args.hf_path_prefix,
                stage=args.stage,
                hf_token=args.hf_token,
                cache_dir=Path(args.output_dir).expanduser().resolve() / ".hf_cache",
            )
            if int(hf_state["next_shard_index"]) >= int(cursor["next_shard_index"]):
                cursor.update(hf_state)
                if int(hf_state["next_shard_index"]) > 0:
                    print(
                        f"[qna-resume:{args.stage}] Cold-VM HF resume from shard_{int(cursor['next_shard_index']):05d} "
                        f"({int(cursor['total_tokens']):,} tokens, {int(cursor['raw_documents_consumed']):,} raw docs)",
                        flush=True,
                    )

    committed_shards: list[dict[str, Any]] = list(cursor.get("committed_shards") or [])
    start_shard_idx = max(int(args.start_shard_idx), int(cursor["next_shard_index"]))
    skip_docs = int(cursor["seen_documents"])
    raw_skip = int(cursor.get("raw_documents_consumed", 0))
    init_source_offsets: dict[str, int] = dict(cursor.get("source_offsets") or {})
    init_cursors: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (cursor.get("cursors") or {}).items()
    }
    if init_cursors:
        summary_cur = " | ".join(
            f"{k}(f={v.get('file_idx', 0)},rg={v.get('row_group', 0)},off={v.get('row_offset', 0)})"
            for k, v in sorted(init_cursors.items())
        )
        print(f"[qna-resume:{args.stage}] O(1) Parquet cursors: {summary_cur}", flush=True)

    prev_tokens = int(cursor["total_tokens"])
    if args.max_total_tokens is not None and prev_tokens >= int(args.max_total_tokens):
        print(f"[qna-data:{args.stage}] target tokens already reached ({prev_tokens:,}).", flush=True)
        return 0

    remaining_tokens = (
        int(args.max_total_tokens) - prev_tokens if args.max_total_tokens is not None else None
    )
    progress: dict[str, Any] = {
        "latest_seen": skip_docs,
        "latest_raw": raw_skip,
        "latest_offsets": dict(init_source_offsets),
        "latest_cursors": {k: dict(v) for k, v in init_cursors.items()},
        "committed_seen": skip_docs,
        "committed_raw": raw_skip,
        "committed_offsets": dict(init_source_offsets),
        "committed_cursors": {k: dict(v) for k, v in init_cursors.items()},
    }

    def _on_seen(count: int) -> None:
        progress["latest_seen"] = skip_docs + int(count) if raw_skip > 0 else int(count)

    def _on_raw(count: int) -> None:
        progress["latest_raw"] = int(count)

    def _on_offsets(offsets: dict[str, int]) -> None:
        progress["latest_offsets"] = dict(offsets)

    def _on_doc_cursor(skey: str, row_cursor: dict[str, Any], tok_len: int) -> None:
        prev_c = progress["latest_cursors"].get(skey) or {}
        progress["latest_cursors"][skey] = {
            "exhausted": bool(row_cursor.get("exhausted", False)),
            "file_idx": int(row_cursor.get("file_idx", 0)),
            "row_group": int(row_cursor.get("row_group", 0)),
            "row_offset": int(row_cursor.get("row_offset", 0)),
            "tokens_emitted": int(prev_c.get("tokens_emitted", 0)) + int(tok_len),
        }

    def _track_committed(stream_iter: Iterable[Any]) -> Iterator[Any]:
        it = iter(stream_iter)
        while True:
            progress["committed_seen"] = progress["latest_seen"]
            progress["committed_raw"] = progress["latest_raw"]
            progress["committed_offsets"] = dict(progress["latest_offsets"])
            progress["committed_cursors"] = {
                k: dict(v) for k, v in progress["latest_cursors"].items()
            }
            try:
                item = next(it)
            except StopIteration:
                progress["committed_seen"] = progress["latest_seen"]
                progress["committed_raw"] = progress["latest_raw"]
                progress["committed_offsets"] = dict(progress["latest_offsets"])
                progress["committed_cursors"] = {
                    k: dict(v) for k, v in progress["latest_cursors"].items()
                }
                return
            yield item

    use_batch_callback = bool(effective_flush_every or args.hf_upload_repo)
    uploader = AsyncShardBatchUploader(maxsize=1) if use_batch_callback else None

    def _on_batch(manifest_paths: list[Path], next_idx: int, batch_tokens: int, batch_docs: int) -> None:
        assert uploader is not None
        uploader.submit(
            manifest_paths=manifest_paths,
            hf_upload_repo=args.hf_upload_repo,
            hf_path_prefix=args.hf_path_prefix,
            hf_token=args.hf_token,
            hf_private=args.hf_private,
            prune_local=(args.hf_upload_repo is not None and not args.no_prune_local),
            compress=args.compress,
            zstd_level=args.zstd_level,
            cursor_path=cursor_path,
            remote_cursor_path=remote_cursor_path,
            stage=args.stage,
            next_shard_index=next_idx,
            total_tokens=prev_tokens + batch_tokens,
            total_documents=int(cursor["total_documents"]) + batch_docs,
            seen_documents=progress["committed_seen"],
            raw_documents_consumed=progress["committed_raw"],
            source_offsets=dict(progress["committed_offsets"]),
            cursors={k: dict(v) for k, v in progress["committed_cursors"].items()},
            committed_shards=committed_shards,
            cache_dir=Path(args.output_dir).expanduser().resolve() / ".hf_cache",
        )

    eos_id = int(tokenizer.eos_token_id)

    def _texts_to_docs(texts: Iterable[str]) -> Iterator[list[int]]:
        buf: list[str] = []
        for txt in texts:
            buf.append(txt)
            if len(buf) >= doc_batch_size:
                yield from _batch_tokenize_texts(buf, tokenizer, eos_id)
                buf.clear()
        if buf:
            yield from _batch_tokenize_texts(buf, tokenizer, eos_id)

    effective_max_docs = (
        args.max_docs_per_source
        if args.max_docs_per_source is not None
        else (None if args.max_total_tokens is not None else 100_000)
    )
    reporter = _QnaProgressReporter(
        stage=args.stage,
        prev_tokens=prev_tokens,
        target_tokens=args.max_total_tokens,
        log_interval_seconds=args.log_interval_seconds,
        uploader=uploader,
    )
    prefetch_dir = Path(args.output_dir).expanduser().resolve() / ".prefetch"

    try:
        if args.stage == "stage1":
            if args.dry_run:
                dry_texts: Iterable[str] = [
                    "Transformers use multi-head self-attention and RMSNorm for sequence modeling.",
                    "Python counts characters reliably inside isolated subprocess sandboxes.",
                    "Packed binary shards preserve EOS document boundaries via uint64 offsets.",
                ] * 16
                token_docs_iter: Iterable[list[int]] = _texts_to_docs(dry_texts)
            else:
                sources = build_stage1_21b_sources(include_starcoder=not args.no_starcoder)
                token_docs_iter = _track_committed(
                    stream_tokenized_documents_parallel(
                        sources,
                        tokenizer=tokenizer,
                        tokenizer_dir=resolved_tok_dir,
                        eos_id=eos_id,
                        workers=workers,
                        doc_batch_size=doc_batch_size,
                        max_total_documents=effective_max_docs,
                        skip_documents=0 if (raw_skip > 0 or init_source_offsets or init_cursors) else skip_docs,
                        raw_skip_documents=raw_skip,
                        source_offsets=init_source_offsets,
                        cursors=init_cursors,
                        prefetch_dir=prefetch_dir,
                        seed=args.seed,
                        hf_token=args.hf_token,
                        enable_quality_filters=args.enable_quality_filters,
                        decontaminate_eval=False,
                        on_document_seen=_on_seen,
                        on_raw_document_consumed=_on_raw,
                        on_source_offsets=_on_offsets,
                        on_doc_cursor=_on_doc_cursor,
                    )
                )
            summary: PackedShardSummary = pack_token_documents_to_shards(
                token_docs_iter,
                args.output_dir,
                vocab_size=vocab_size,
                token_dtype=args.token_dtype,
                shard_prefix=args.shard_prefix or "stage1",
                shard_tokens=args.shard_tokens,
                max_total_tokens=remaining_tokens,
                stage="stage1",
                start_shard_index=start_shard_idx,
                flush_every_shards=effective_flush_every,
                flush_interval_seconds=effective_flush_interval,
                on_shard_batch=_on_batch if use_batch_callback else None,
                on_progress=reporter.on_progress,
            )
        elif args.stage == "stage2":
            if args.dry_run:
                docs: Iterable[str] = [
                    format_stage2_conversation(t, include_eos=True)
                    for t in build_builtin_stage2_traces() * 8
                ]
                token_docs_iter = _texts_to_docs(docs)
            else:
                sources = build_stage2_4b_sources(
                    include_starcoder=not args.no_starcoder,
                    smoltalk2_split=args.smoltalk2_split,
                    math_source=args.math_source,
                    code_source=args.code_source,
                    max_mid_tokens=args.max_mid_tokens,
                )
                token_docs_iter = _track_committed(
                    stream_tokenized_documents_parallel(
                        sources,
                        tokenizer=tokenizer,
                        tokenizer_dir=resolved_tok_dir,
                        eos_id=eos_id,
                        workers=workers,
                        doc_batch_size=doc_batch_size,
                        max_total_documents=(
                            effective_max_docs
                            if args.max_docs_per_source is not None
                            else args.max_conversations
                        ),
                        skip_documents=0 if (raw_skip > 0 or init_source_offsets or init_cursors) else skip_docs,
                        raw_skip_documents=raw_skip,
                        source_offsets=init_source_offsets,
                        cursors=init_cursors,
                        prefetch_dir=prefetch_dir,
                        seed=args.seed,
                        hf_token=args.hf_token,
                        enable_quality_filters=args.enable_quality_filters,
                        decontaminate_eval=args.decontaminate_eval,
                        eval_path=args.eval_benchmark,
                        on_document_seen=_on_seen,
                        on_raw_document_consumed=_on_raw,
                        on_source_offsets=_on_offsets,
                        on_doc_cursor=_on_doc_cursor,
                    )
                )
            summary = pack_token_documents_to_shards(
                token_docs_iter,
                args.output_dir,
                vocab_size=vocab_size,
                token_dtype=args.token_dtype,
                shard_prefix=args.shard_prefix or "stage2",
                shard_tokens=args.shard_tokens,
                max_total_tokens=remaining_tokens,
                stage="stage2",
                start_shard_index=start_shard_idx,
                flush_every_shards=effective_flush_every,
                flush_interval_seconds=effective_flush_interval,
                on_shard_batch=_on_batch if use_batch_callback else None,
                on_progress=reporter.on_progress,
            )
        else:
            trajectories: Iterable[Sequence[Mapping[str, Any]]]
            if args.use_smoltalk2_sft and not args.dry_run:
                trajectories = stream_smoltalk2_sft_trajectories(
                    split=args.smoltalk2_split,
                    max_examples=args.max_conversations,
                    max_tokens=args.max_sft_tokens,
                    allow_non_english_or_think=args.allow_non_english_or_think,
                    tool_mix_ratio=args.tool_mix_ratio,
                    tokenizer=tokenizer,
                    eval_path=args.eval_benchmark,
                    hf_token=args.hf_token,
                )
            else:
                trajectories = build_stage3_tool_and_abstention_trajectories(
                    target_count=16 if args.dry_run else 64,
                    eval_path=args.eval_benchmark,
                    decontaminate=args.decontaminate_eval,
                    seed=args.seed,
                )
            if not args.dry_run:
                trajectories = deduplicate_and_decontaminate_sft(
                    trajectories,
                    eval_path=args.eval_benchmark,
                    decontaminate=args.decontaminate_eval,
                    deduplicate_prompts=args.dedup_prompts,
                )
            enc_in: list[list[int]] = []
            enc_tgt: list[list[int]] = []
            enc_msk: list[list[int]] = []
            sft_max_len = min(int(args.seq_len), int(args.max_sft_tokens))
            for turns in trajectories:
                item = encode_sft_trajectory(
                    turns,
                    tokenizer,
                    max_length=sft_max_len,
                    skip_if_exceeds_max_length=not args.allow_sft_truncation,
                )
                if item is None:
                    continue
                enc_in.append(item["input_ids"])
                enc_tgt.append(item["target_ids"])
                enc_msk.append(item["loss_mask"])
            summary = pack_token_documents_to_shards(
                enc_in,
                args.output_dir,
                vocab_size=vocab_size,
                token_dtype=args.token_dtype,
                shard_prefix=args.shard_prefix or "stage3_sft",
                shard_tokens=args.shard_tokens,
                target_id_documents=enc_tgt,
                loss_mask_documents=enc_msk,
                stage="stage3",
                start_shard_index=start_shard_idx,
                flush_every_shards=effective_flush_every,
                flush_interval_seconds=effective_flush_interval,
                on_shard_batch=_on_batch if use_batch_callback else None,
                on_progress=reporter.on_progress,
            )
    finally:
        if uploader is not None:
            uploader.close()

    if cursor_path is not None and not use_batch_callback:
        save_pack_cursor(
            cursor_path,
            {
                "next_shard_index": summary.next_shard_index,
                "total_tokens": prev_tokens + summary.total_tokens,
                "total_documents": int(cursor["total_documents"]) + summary.total_documents,
                "seen_documents": progress["committed_seen"],
                "raw_documents_consumed": progress["committed_raw"],
            },
        )

    print(
        f"[qna-data:{summary.stage}] shards={len(summary.manifest_paths)} "
        f"tokens={summary.total_tokens:,} docs={summary.total_documents:,} "
        f"next_shard={summary.next_shard_index} sidecars={summary.has_sidecars} -> {summary.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
