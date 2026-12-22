#!/usr/bin/env python3
"""Resumable single-owner data pipeline for nano (46M-90M) general-Q&A + search models.

Unifies:
  - ``nano_scrubber.py`` (NFC, conditional ftfy, HTML strip, PII redaction, exact & bounded
    MinHash cross-dataset dedup, wired SHA-1 + 13-gram decontamination)
  - ``qna_superbpe.py`` (Rust PUA-A two-stage SuperBPE + BPE sweep)
  - ``qna_parquet_stream.py`` (O(1) Parquet file/row-group/row-offset prefetch & resume)
  - ``qna_shard_writer.py`` (vectorized explicit_v1 uint16 shards + periodic zstd/hf_xet)
  - ``qna_scrubber.py`` (SmolTalk2 English _no_think allowlist & strip_think_blocks)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import re
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# Guard against accidental TPU autoload / tqdm spam on CPU workers.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from nano_scrubber import (
    BoundedMinHashDeduplicator,
    Decontaminator,
    ExactTextDeduplicator,
    FilterStats,
    clean_nano_document,
    text_dedup_hash,
)
from qna_parquet_stream import QnaParquetDomainReader, discover_source_parquet_files
from qna_scrubber import (
    is_allowed_smoltalk2_split,
    strip_think_blocks,
)
from qna_shard_writer import (
    AsyncShardBatchUploader,
    PackedShardSummary,
    default_remote_cursor_path,
    enable_hf_xet,
    load_hf_resume_state,
    load_pack_cursor,
    pack_token_documents_to_shards,
    save_pack_cursor,
)
from qna_superbpe import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    QNA_SPECIAL_TOKENS,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
    run_tokenizer_sweep,
    validate_qna_tokenizer,
)

# ---------------------------------------------------------------------------
# Default dataset specs & license metadata
# ---------------------------------------------------------------------------

DEFAULT_FINEWEB_REPO = "HuggingFaceFW/fineweb_edu_100BT"
FALLBACK_FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FALLBACK_FINEWEB_CONFIG = "sample-100BT"
DEFAULT_DCLM_REPO = "HuggingFaceFW/dclm_100BT"
DEFAULT_COSMOPEDIA_REPO = "HuggingFaceTB/smollm-corpus"
DEFAULT_COSMOPEDIA_CONFIG = "cosmopedia-v2"

DATASET_LICENSES: dict[str, str] = {
    "google-research-datasets/natural_questions": "CC-BY-SA-3.0",
    "microsoft/ms_marco": "MIT / research (check MS MARCO terms)",
    "hotpotqa/hotpot_qa": "CC-BY-SA-4.0",
    "nvidia/Nemotron-SFT-Agentic-v4": "CC-BY-4.0 / NVIDIA Open Model License",
    "nvidia/When2Call": "CC-BY-4.0",
    "HuggingFaceTB/smoltalk2": "Apache-2.0",
    DEFAULT_FINEWEB_REPO: "ODC-By-1.0",
    FALLBACK_FINEWEB_REPO: "ODC-By-1.0",
    DEFAULT_DCLM_REPO: "CC-BY-4.0",
    DEFAULT_COSMOPEDIA_REPO: "Apache-2.0",
}

_STAGES = (
    "tokenizer_sweep",
    "ablation",
    "pretrain",
    "midtrain",
    "anneal",
    "sft",
    "pref",
    "rl",
    "all",
)

_REASONING_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------------------
# Mix & dynamic column helpers
# ---------------------------------------------------------------------------

def build_pretrain_mix(
    *,
    fineweb_repo: str = DEFAULT_FINEWEB_REPO,
    dclm_repo: str = DEFAULT_DCLM_REPO,
    cosmopedia_ratio: float = 0.05,
    cosmopedia_repo: str = DEFAULT_COSMOPEDIA_REPO,
    cosmopedia_config: str = DEFAULT_COSMOPEDIA_CONFIG,
) -> list[dict[str, Any]]:
    """Compute exact source weights: 57/38/5 with cosmopedia=0.05, or 60/40 when 0.0."""
    c_ratio = max(0.0, min(0.5, float(cosmopedia_ratio)))
    rem = 1.0 - c_ratio
    specs: list[dict[str, Any]] = [
        {
            "name": "fineweb_edu",
            "repo_id": fineweb_repo,
            "config": None,
            "weight": round(rem * 0.60, 6),
            "path_prefix": None,
        },
        {
            "name": "dclm",
            "repo_id": dclm_repo,
            "config": None,
            "weight": round(rem * 0.40, 6),
            "path_prefix": None,
        },
    ]
    if c_ratio > 0.0:
        specs.append(
            {
                "name": "cosmopedia_v2",
                "repo_id": cosmopedia_repo,
                "config": cosmopedia_config,
                "weight": round(c_ratio, 6),
                "path_prefix": cosmopedia_config,
            }
        )
    return specs


def _pick_text_column(row: Mapping[str, Any]) -> str | None:
    """Dynamically pick the prose text column from a dataset row."""
    for key in ("text", "content", "document", "passage"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _extract_language(row: Mapping[str, Any]) -> tuple[str | None, float | None]:
    lang = row.get("language")
    lang_str = str(lang) if lang is not None else None
    score = row.get("language_score")
    lang_score = float(score) if isinstance(score, (int, float)) else None
    return lang_str, lang_score


def _resolve_hf_token(hf_token: str | None = None) -> str | None:
    return hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def _default_worker_count() -> int:
    return max(1, min((os.cpu_count() or 2) - 1, 16))


# ---------------------------------------------------------------------------
# Offline synthetic smoke corpus
# ---------------------------------------------------------------------------

_SYNTH_TOPICS = (
    "photosynthesis converts sunlight into chemical energy inside plant chloroplasts while releasing oxygen into the atmosphere.",
    "distributed consensus algorithms allow independent servers to agree on a replicated log despite temporary network partitions.",
    "medieval trade routes connected coastal ports across Asia, Africa, and Europe, exchanging spices, textiles, and scholarly texts.",
    "modern meteorology combines satellite radiance measurements with numerical weather prediction grids to forecast storm tracks.",
    "cellular respiration oxidizes glucose across glycolysis, the citric acid cycle, and oxidative phosphorylation to synthesize ATP.",
    "plate tectonics explains earthquakes, volcanic arcs, and mountain building as lithospheric plates drift over the convective mantle.",
    "public key cryptography relies on mathematically asymmetric trapdoor functions so messages can be verified without sharing secrets.",
    "urban transit systems reduce congestion when high-frequency rail corridors integrate smoothly with local bicycle and bus networks.",
)


_SYNTH_VAL_TOPICS = (
    "glaciers carve steep mountain valleys slowly while transporting gravel, silt, and boulders toward coastal basins.",
    "barometric pressure gradients drive regional wind currents across continental plains and maritime straits.",
    "roman aqueducts relied on carefully surveyed stone arches to deliver fresh spring water across distant hills.",
    "quantum tunneling permits subatomic particles to traverse narrow potential barriers in semiconductor junctions.",
)


def _generate_synthetic_docs(count: int, *, seed: int = 42, prefix: str = "doc") -> list[str]:
    """Generate distinct, clean, English prose documents for offline smoke tests."""
    rng = random.Random(seed)
    pool = _SYNTH_VAL_TOPICS if prefix == "val" else _SYNTH_TOPICS
    docs: list[str] = []
    for i in range(count):
        t1 = pool[i % len(pool)]
        t2 = pool[(i * 3 + 1) % len(pool)]
        t3 = pool[(i * 5 + 2) % len(pool)]
        salt_num = rng.randint(1000, 999999)
        if prefix == "val":
            body = (
                f"Evaluation note {i} ({salt_num}): Field observers recorded that {t1} "
                f"Further measurements confirmed that {t2} "
                f"Independent review indicates that {t3} "
                f"These archived benchmarks evaluate general comprehension on unseen passages."
            )
        else:
            body = (
                f"Section {i} ({prefix} record {salt_num}): Researchers carefully studied how {t1} "
                f"In parallel, engineers observed that {t2} "
                f"Historical archives further note that {t3} "
                f"Combining empirical observations with reproducible experiments helps teams verify "
                f"conclusions cleanly and communicate results clearly to readers across disciplines."
            )
        docs.append(body)
    return docs


def _generate_synthetic_rl_prompts(count: int = 24) -> list[dict[str, str]]:
    prompts: list[dict[str, str]] = []
    for i in range(count):
        q = f"What key fact explains synthetic phenomenon number {90000 + i} in scientific review?"
        prompts.append(
            {
                "prompt": f"{USER_TOKEN} {q} {ASSISTANT_TOKEN} ",
                "question": q,
                "answer": f"Synthetic reference answer {90000 + i}.",
                "prompt_sha1": text_dedup_hash(q, algo="sha1"),
                "source": "synthetic_smoke",
                "license": "synthetic",
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# Multiprocess worker tokenizer (raw tokenizers.Tokenizer.from_file)
# ---------------------------------------------------------------------------

_WORKER_TOKENIZER: Any = None
_WORKER_EOS_ID: int = 0


def _init_tok_worker(tokenizer_json_path: str, eos_id: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_EOS_ID
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer

    _WORKER_TOKENIZER = Tokenizer.from_file(tokenizer_json_path)
    _WORKER_EOS_ID = int(eos_id)


def _worker_encode_batch(texts: list[str]) -> list[list[int]]:
    encs = _WORKER_TOKENIZER.encode_batch(texts, add_special_tokens=False)
    eos = _WORKER_EOS_ID
    return [list(e.ids) + [eos] for e in encs]


def _encode_docs_batched(
    docs: Sequence[str],
    *,
    tokenizer_dir: str | Path,
    eos_id: int,
    workers: int = 1,
    batch_size: int = 512,
) -> list[list[int]]:
    """Encode cleaned documents with raw ``tokenizers.Tokenizer.encode_batch``."""
    if not docs:
        return []
    tok_json = str(Path(tokenizer_dir).expanduser().resolve() / "tokenizer.json")
    chunks = [list(docs[i : i + batch_size]) for i in range(0, len(docs), batch_size)]

    if workers <= 1 or len(chunks) <= 1:
        from tokenizers import Tokenizer

        fast_tok = Tokenizer.from_file(tok_json)
        out: list[list[int]] = []
        for ch in chunks:
            encs = fast_tok.encode_batch(ch, add_special_tokens=False)
            for e in encs:
                out.append(list(e.ids) + [int(eos_id)])
        return out

    out = []
    with ProcessPoolExecutor(
        max_workers=int(workers),
        initializer=_init_tok_worker,
        initargs=(tok_json, int(eos_id)),
    ) as pool:
        for encoded_chunk in pool.map(_worker_encode_batch, chunks):
            out.extend(encoded_chunk)
    return out


# ---------------------------------------------------------------------------
# Streaming HF Parquet reader (O(1) cursor resume) + fallback datasets stream
# ---------------------------------------------------------------------------

def _iter_source_rows_with_cursor(
    spec: Mapping[str, Any],
    *,
    cursor_state: dict[str, Any],
    hf_token: str | None,
    prefetch_root: Path,
    batch_size: int = 512,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield ``(row_dict, cursor_snapshot)`` using O(1) Parquet stream with HF fallback."""
    repo_id = str(spec["repo_id"])
    path_prefix = spec.get("path_prefix")
    source_name = str(spec["name"])
    cfg = spec.get("config")

    # Try Parquet O(1) path first.
    entries: list[Any] = []
    try:
        entries = discover_source_parquet_files(
            repo_id=repo_id,
            path_prefix=path_prefix,
            token=hf_token,
        )
    except Exception as exc:
        if repo_id == DEFAULT_FINEWEB_REPO:
            print(f"[nano_data] Falling back from {DEFAULT_FINEWEB_REPO} to {FALLBACK_FINEWEB_REPO}/{FALLBACK_FINEWEB_CONFIG}: {exc}")
            repo_id = FALLBACK_FINEWEB_REPO
            cfg = FALLBACK_FINEWEB_CONFIG
            path_prefix = f"sample/100BT"
            try:
                entries = discover_source_parquet_files(
                    repo_id=repo_id,
                    path_prefix=path_prefix,
                    token=hf_token,
                )
            except Exception as exc2:
                print(f"[nano_data] Fallback Parquet discovery failed: {exc2}")
        else:
            print(f"[nano_data] Parquet discovery failed for {repo_id}: {exc}")

    if entries:
        reader = QnaParquetDomainReader(
            domain=source_name,
            files=entries,
            cursor=dict(cursor_state),
            prefetch_root=prefetch_root,
            token=hf_token,
            batch_size=batch_size,
        )
        while True:
            batch = reader.next_batch()
            if batch is None:
                break
            rows, cursors = batch
            for r, c in zip(rows, cursors):
                yield r, c
        return

    # Fallback: datasets streaming (honors row_offset skip).
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    ds = load_dataset(repo_id, cfg, **kwargs) if cfg else load_dataset(repo_id, **kwargs)
    skip_rows = int(cursor_state.get("row_offset", 0))
    if skip_rows > 0:
        ds = ds.skip(skip_rows)
    row_idx = skip_rows
    for row in ds:
        row_idx += 1
        yield dict(row), {
            "exhausted": False,
            "file_idx": 0,
            "row_group": 0,
            "row_offset": row_idx,
            "tokens_emitted": int(cursor_state.get("tokens_emitted", 0)),
        }


# ---------------------------------------------------------------------------
# Critical val_meta.json byte-parity packer (NO max_tokens truncation!)
# ---------------------------------------------------------------------------

def pack_validation_parity(
    val_docs: Sequence[str],
    *,
    output_dir: Path,
    bpe_tok_dir: Path,
    superbpe_tok_dir: Path,
    bpe_vocab_size: int,
    superbpe_vocab_size: int,
    eos_id: int,
    workers: int = 1,
) -> dict[str, Any]:
    """Pack the exact same full ``val_docs`` list with NO ``max_tokens`` truncation.

    Guarantees ``bpe_val_bytes == superbpe_val_bytes == val_utf8_bytes`` and writes
    ``val_meta.json`` asserting ``val_bytes_match is True``.
    """
    if not val_docs:
        raise ValueError("val_docs must be non-empty for validation parity packing.")

    raw_bytes_list = [d.encode("utf-8") for d in val_docs]
    val_utf8_bytes = sum(len(b) for b in raw_bytes_list)
    sha1 = hashlib.sha1()
    for b in raw_bytes_list:
        sha1.update(b)
    val_raw_sha1 = sha1.hexdigest()

    bpe_out = output_dir / "shards_bpe" / "val"
    sp_out = output_dir / "shards_superbpe" / "val"
    bpe_out.mkdir(parents=True, exist_ok=True)
    sp_out.mkdir(parents=True, exist_ok=True)

    bpe_ids = _encode_docs_batched(
        val_docs, tokenizer_dir=bpe_tok_dir, eos_id=eos_id, workers=workers
    )
    sp_ids = _encode_docs_batched(
        val_docs, tokenizer_dir=superbpe_tok_dir, eos_id=eos_id, workers=workers
    )

    # No max_total_tokens cap: set shard_tokens strictly above total tokens so every doc lands.
    bpe_total = sum(len(x) for x in bpe_ids)
    sp_total = sum(len(x) for x in sp_ids)

    bpe_summary = pack_token_documents_to_shards(
        bpe_ids,
        bpe_out,
        vocab_size=bpe_vocab_size,
        token_dtype="uint16",
        shard_prefix="val",
        shard_tokens=max(1, bpe_total + 1),
        max_total_tokens=None,
        stage="val",
    )
    sp_summary = pack_token_documents_to_shards(
        sp_ids,
        sp_out,
        vocab_size=superbpe_vocab_size,
        token_dtype="uint16",
        shard_prefix="val",
        shard_tokens=max(1, sp_total + 1),
        max_total_tokens=None,
        stage="val",
    )

    # Confirm byte count from the exact packed doc slices (always equal when no truncation).
    bpe_val_bytes = sum(len(val_docs[i].encode("utf-8")) for i in range(bpe_summary.total_documents))
    superbpe_val_bytes = sum(len(val_docs[i].encode("utf-8")) for i in range(sp_summary.total_documents))
    val_bytes_match = (
        bpe_val_bytes == val_utf8_bytes
        and superbpe_val_bytes == val_utf8_bytes
        and bpe_summary.total_documents == len(val_docs)
        and sp_summary.total_documents == len(val_docs)
    )
    if not val_bytes_match:
        raise RuntimeError(
            f"Validation byte parity FAILED: raw={val_utf8_bytes}, "
            f"bpe={bpe_val_bytes} ({bpe_summary.total_documents} docs), "
            f"superbpe={superbpe_val_bytes} ({sp_summary.total_documents} docs)"
        )

    meta = {
        "val_doc_count": len(val_docs),
        "val_utf8_bytes": int(val_utf8_bytes),
        "val_raw_sha1": val_raw_sha1,
        "bpe_val_bytes": int(bpe_val_bytes),
        "superbpe_val_bytes": int(superbpe_val_bytes),
        "bpe_val_tokens": int(bpe_summary.total_tokens),
        "superbpe_val_tokens": int(sp_summary.total_tokens),
        "bpe_bytes_per_token": round(bpe_val_bytes / max(1, bpe_summary.total_tokens), 4),
        "superbpe_bytes_per_token": round(superbpe_val_bytes / max(1, sp_summary.total_tokens), 4),
        "val_bytes_match": bool(val_bytes_match),
    }
    meta_path = output_dir / "val_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Real loaders for midtrain, anneal, sft, pref, rl (no placeholders in live mode)
# ---------------------------------------------------------------------------

def _iter_midtrain_docs(
    *,
    hf_token: str | None,
    max_docs: int,
    synthetic_smoke: bool,
) -> tuple[list[str], list[dict[str, str]]]:
    """Load reading-comprehension QA prose + license metadata."""
    licenses_used: list[dict[str, str]] = []
    if synthetic_smoke:
        return _generate_synthetic_docs(max_docs, seed=101, prefix="midtrain"), [
            {"dataset": "synthetic_smoke", "license": "synthetic"}
        ]
    from datasets import load_dataset

    docs: list[str] = []
    sources = [
        ("google-research-datasets/natural_questions", "default", "train"),
        ("microsoft/ms_marco", "v2.1", "train"),
        ("hotpotqa/hotpot_qa", "distractor", "train"),
    ]
    per_source = max(1, max_docs // len(sources))
    kwargs = {"streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    for repo_id, cfg, split in sources:
        loaded = 0
        try:
            ds = load_dataset(repo_id, cfg, split=split, **kwargs)
            licenses_used.append({"dataset": repo_id, "config": cfg, "license": DATASET_LICENSES.get(repo_id, "unknown")})
            for row in ds:
                if loaded >= per_source:
                    break
                if repo_id.endswith("natural_questions"):
                    q = str((row.get("question") or {}).get("text", "")).strip()
                    ctx = str((row.get("document") or {}).get("title", "")).strip()
                    text = f"Question: {q}\nReference Title: {ctx}\n" if q else ""
                elif repo_id.endswith("ms_marco"):
                    q = str(row.get("query", "")).strip()
                    passages = (row.get("passages") or {}).get("passage_text") or []
                    ans = " ".join(str(a) for a in (row.get("answers") or []) if str(a).strip())
                    ctx = "\n".join(str(p) for p in passages[:2] if str(p).strip())
                    text = f"Question: {q}\n{ctx}\nAnswer: {ans}\n" if q and ctx else ""
                else:
                    q = str(row.get("question", "")).strip()
                    ans = str(row.get("answer", "")).strip()
                    ctx_obj = row.get("context") or {}
                    titles = ctx_obj.get("title") or []
                    sents = ctx_obj.get("sentences") or []
                    chunks = [
                        f"{t}: {' '.join(s)}" for t, s in zip(titles[:3], sents[:3])
                    ]
                    ctx = "\n".join(chunks)
                    text = f"Question: {q}\n{ctx}\nAnswer: {ans}\n" if q and ctx else ""
                if text:
                    docs.append(text)
                    loaded += 1
        except Exception as exc:
            print(f"[nano_data] Warning: midtrain source {repo_id} skipped: {exc}")
    return docs, licenses_used


def _iter_anneal_docs(
    *,
    hf_token: str | None,
    max_docs: int,
    synthetic_smoke: bool,
) -> tuple[list[str], list[dict[str, str]]]:
    """Load concise QA + date-aware ``Today is YYYY-MM-DD.`` framing examples."""
    today_str = date.today().isoformat()
    base_docs, licenses_used = _iter_midtrain_docs(
        hf_token=hf_token,
        max_docs=max_docs,
        synthetic_smoke=synthetic_smoke,
    )
    framed: list[str] = []
    for i, doc in enumerate(base_docs):
        if i % 3 == 0:
            framed.append(f"Today is {today_str}.\n{doc}")
        else:
            framed.append(doc)
    return framed, licenses_used


def _build_grounded_search_sft_rows() -> list[dict[str, Any]]:
    """Build deterministic grounded <|search|> and abstention SFT rows using QNA_SPECIAL_TOKENS."""
    return [
        {
            "source": "grounded_search_builtin",
            "text": (
                f"{USER_TOKEN} When was the James Webb Space Telescope launched? {END_TOKEN}\n"
                f"{ASSISTANT_TOKEN} {SEARCH_OPEN_TOKEN} James Webb Space Telescope launch date {SEARCH_CLOSE_TOKEN}\n"
                f"{TOOL_OUT_OPEN_TOKEN} NASA launched the James Webb Space Telescope on December 25, 2021 from French Guiana. {TOOL_OUT_CLOSE_TOKEN}\n"
                f"The James Webb Space Telescope was launched on December 25, 2021 from French Guiana. {END_TOKEN}{EOS_TOKEN}"
            ),
        },
        {
            "source": "grounded_abstention_builtin",
            "text": (
                f"{USER_TOKEN} What is the private internal access code for server room 4B? {END_TOKEN}\n"
                f"{ASSISTANT_TOKEN} I do not have access to private internal security codes and cannot provide that information. {END_TOKEN}{EOS_TOKEN}"
            ),
        },
    ]


def _load_sft_rows(
    *,
    hf_token: str | None,
    max_rows: int,
    synthetic_smoke: bool,
    decontam: Decontaminator,
    stats: FilterStats,
) -> list[dict[str, Any]]:
    """Load real SFT rows from Nemotron-SFT-Agentic-v4, When2Call, SmolTalk2 + grounded search."""
    rows: list[dict[str, Any]] = []
    if synthetic_smoke:
        for i in range(max(4, min(max_rows, 20))):
            txt = (
                f"{USER_TOKEN} Explain topic {i} concisely. {END_TOKEN}\n"
                f"{ASSISTANT_TOKEN} Topic {i} describes a structured factual concept for testing. {END_TOKEN}{EOS_TOKEN}"
            )
            reason = decontam.is_contaminated(txt)
            if reason == "sha1":
                stats.dropped_decontam_sha1 += 1
                continue
            if reason == "13gram":
                stats.dropped_decontam_13gram += 1
                continue
            rows.append({"source": "synthetic_smoke", "text": txt})
        rows.extend(_build_grounded_search_sft_rows())
        return rows

    from datasets import load_dataset

    kwargs = {"streaming": True}
    if hf_token:
        kwargs["token"] = hf_token

    def _accept(text: str, source: str) -> bool:
        stats.seen += 1
        reason = decontam.is_contaminated(text)
        if reason == "sha1":
            stats.dropped_decontam_sha1 += 1
            return False
        if reason == "13gram":
            stats.dropped_decontam_13gram += 1
            return False
        stats.kept += 1
        rows.append({"source": source, "text": text})
        return True

    # 1. nvidia/Nemotron-SFT-Agentic-v4 (knowledge_agent / web-search rows, strip reasoning_content)
    try:
        ds = load_dataset("nvidia/Nemotron-SFT-Agentic-v4", split="train", **kwargs)
        added = 0
        for row in ds:
            if added >= max_rows // 3:
                break
            msgs = row.get("messages") or []
            parts: list[str] = []
            for m in msgs:
                role = str(m.get("role", "")).lower()
                content = _REASONING_TAG_RE.sub("", str(m.get("content", ""))).strip()
                # Explicitly strip reasoning_content field.
                if role == "user" and content:
                    parts.append(f"{USER_TOKEN} {content} {END_TOKEN}")
                elif role == "tool" and content:
                    parts.append(f"{TOOL_OUT_OPEN_TOKEN} {content} {TOOL_OUT_CLOSE_TOKEN}")
                elif role == "assistant" and content:
                    parts.append(f"{ASSISTANT_TOKEN} {content} {END_TOKEN}")
            if parts and _accept("\n".join(parts) + EOS_TOKEN, "nvidia/Nemotron-SFT-Agentic-v4"):
                added += 1
    except Exception as exc:
        print(f"[nano_data] Warning: Nemotron-SFT-Agentic-v4 skipped: {exc}")

    # 2. nvidia/When2Call (train_sft)
    try:
        ds = load_dataset("nvidia/When2Call", split="train_sft", **kwargs)
        added = 0
        for row in ds:
            if added >= max_rows // 3:
                break
            msgs = row.get("messages") or []
            parts = []
            for m in msgs:
                role = str(m.get("role", "")).lower()
                content = strip_think_blocks(str(m.get("content", ""))).strip()
                if role == "user" and content:
                    parts.append(f"{USER_TOKEN} {content} {END_TOKEN}")
                elif role == "assistant" and content:
                    parts.append(f"{ASSISTANT_TOKEN} {content} {END_TOKEN}")
            if parts and _accept("\n".join(parts) + EOS_TOKEN, "nvidia/When2Call"):
                added += 1
    except Exception as exc:
        print(f"[nano_data] Warning: When2Call train_sft skipped: {exc}")

    # 3. HuggingFaceTB/smoltalk2 (English _no_think allowlist)
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk2", "SFT", split="smoltalk_everyday_convs_reasoning_Qwen3_32B_no_think", **kwargs)
        added = 0
        for row in ds:
            if added >= max_rows // 3:
                break
            split_name = str(row.get("source") or "smoltalk_everyday_convs_reasoning_Qwen3_32B_no_think")
            if not is_allowed_smoltalk2_split(split_name, stage="sft"):
                continue
            msgs = row.get("messages") or []
            parts = []
            for m in msgs:
                role = str(m.get("role", "")).lower()
                content = strip_think_blocks(str(m.get("content", ""))).strip()
                if role == "user" and content:
                    parts.append(f"{USER_TOKEN} {content} {END_TOKEN}")
                elif role == "assistant" and content:
                    parts.append(f"{ASSISTANT_TOKEN} {content} {END_TOKEN}")
            if parts and _accept("\n".join(parts) + EOS_TOKEN, "HuggingFaceTB/smoltalk2"):
                added += 1
    except Exception as exc:
        print(f"[nano_data] Warning: smoltalk2 SFT skipped: {exc}")

    for item in _build_grounded_search_sft_rows():
        _accept(item["text"], item["source"])

    return rows


def _load_pref_rows(
    *,
    hf_token: str | None,
    max_rows: int,
    synthetic_smoke: bool,
    extra_jsonl: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if synthetic_smoke:
        for i in range(max(2, min(max_rows, 8))):
            rows.append(
                {
                    "prompt": f"{USER_TOKEN} Question {i}? {ASSISTANT_TOKEN} ",
                    "chosen": f"Grounded accurate answer {i}. {END_TOKEN}",
                    "rejected": f"Fabricated unsupported claim {i}. {END_TOKEN}",
                    "source": "synthetic_smoke",
                }
            )
    else:
        from datasets import load_dataset

        kwargs = {"streaming": True}
        if hf_token:
            kwargs["token"] = hf_token
        try:
            ds = load_dataset("nvidia/When2Call", split="train_pref", **kwargs)
            for i, row in enumerate(ds):
                if i >= max_rows:
                    break
                chosen = str(row.get("chosen", "")).strip()
                rejected = str(row.get("rejected", "")).strip()
                prompt = str(row.get("prompt", "")).strip()
                if chosen and rejected:
                    rows.append(
                        {
                            "prompt": prompt,
                            "chosen": chosen,
                            "rejected": rejected,
                            "source": "nvidia/When2Call",
                        }
                    )
        except Exception as exc:
            print(f"[nano_data] Warning: When2Call train_pref skipped: {exc}")

    if extra_jsonl and Path(extra_jsonl).exists():
        with Path(extra_jsonl).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("chosen") and obj.get("rejected"):
                    rows.append(obj)
    return rows


def _load_rl_prompts(
    *,
    hf_token: str | None,
    max_prompts: int,
    synthetic_smoke: bool,
) -> list[dict[str, str]]:
    if synthetic_smoke:
        return _generate_synthetic_rl_prompts(max(4, min(max_prompts, 24)))
    from datasets import load_dataset

    prompts: list[dict[str, str]] = []
    seen_sha1: set[str] = set()
    kwargs = {"streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    for repo_id, cfg, split in (
        ("google-research-datasets/natural_questions", "default", "train"),
        ("hotpotqa/hotpot_qa", "distractor", "train"),
    ):
        try:
            ds = load_dataset(repo_id, cfg, split=split, **kwargs)
            for row in ds:
                if len(prompts) >= max_prompts:
                    break
                if repo_id.endswith("natural_questions"):
                    q = str((row.get("question") or {}).get("text", "")).strip()
                    ans = ""
                else:
                    q = str(row.get("question", "")).strip()
                    ans = str(row.get("answer", "")).strip()
                if not q:
                    continue
                p_sha1 = text_dedup_hash(q, algo="sha1")
                if p_sha1 in seen_sha1:
                    continue
                seen_sha1.add(p_sha1)
                prompts.append(
                    {
                        "prompt": f"{USER_TOKEN} {q} {ASSISTANT_TOKEN} ",
                        "question": q,
                        "answer": ans,
                        "prompt_sha1": p_sha1,
                        "source": repo_id,
                        "license": DATASET_LICENSES.get(repo_id, "unknown"),
                    }
                )
        except Exception as exc:
            print(f"[nano_data] Warning: RL prompt source {repo_id} skipped: {exc}")
    return prompts


# ---------------------------------------------------------------------------
# CLI & main orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-owner nano data pipeline (DataClean).")
    p.add_argument("--stage", choices=_STAGES, default="ablation")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--stage1-ratio", type=float, default=0.80)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--target-tokens", type=int, default=5_000_000)
    p.add_argument("--shard-tokens", type=int, default=50_000_000)
    p.add_argument("--tokenizer-train-docs", type=int, default=50_000)
    p.add_argument("--val-target-bytes", type=int, default=512_000)
    p.add_argument("--val-max-docs", type=int, default=256)
    p.add_argument("--fineweb-repo", default=DEFAULT_FINEWEB_REPO)
    p.add_argument("--dclm-repo", default=DEFAULT_DCLM_REPO)
    p.add_argument("--cosmopedia-ratio", type=float, default=0.05)
    p.add_argument("--eval-jsonl", default=None)
    p.add_argument("--pref-jsonl", default=None)
    p.add_argument("--enable-minhash", action="store_true")
    p.add_argument("--minhash-threshold", type=float, default=0.80)
    p.add_argument("--minhash-max-docs", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=_default_worker_count())
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--flush-every-shards", type=int, default=8)
    p.add_argument("--flush-interval-seconds", type=float, default=300.0)
    p.add_argument("--compress", choices=("none", "zstd"), default="zstd")
    p.add_argument("--zstd-level", type=int, default=3)
    p.add_argument("--hf-upload-repo", default=None)
    p.add_argument("--hf-path-prefix", default="nano")
    p.add_argument("--hf-token", default=None)
    p.add_argument("--cursor-file", default=None)
    p.add_argument("--no-resume-from-hf", action="store_true")
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--midtrain-max-docs", type=int, default=2000)
    p.add_argument("--sft-max-rows", type=int, default=2000)
    p.add_argument("--pref-max-rows", type=int, default=1000)
    p.add_argument("--rl-max-prompts", type=int, default=1000)
    return p.parse_args(argv)


def _sample_and_clean_pretrain_docs(
    *,
    mix_specs: Sequence[Mapping[str, Any]],
    max_docs: int,
    hf_token: str | None,
    prefetch_root: Path,
    stats: FilterStats,
    exact_dedup: ExactTextDeduplicator,
    minhash_dedup: BoundedMinHashDeduplicator | None,
    decontam: Decontaminator | None,
    cursor_map: dict[str, dict[str, Any]],
    synthetic_smoke: bool,
    seed: int = 42,
    synthetic_prefix: str = "pretrain",
) -> list[str]:
    """Collect cleaned, cross-dataset deduped, and decontaminated documents."""
    if synthetic_smoke:
        raw_docs = _generate_synthetic_docs(max_docs * 2, seed=seed, prefix=synthetic_prefix)
        cleaned_out: list[str] = []
        for raw in raw_docs:
            if len(cleaned_out) >= max_docs:
                break
            c = clean_nano_document(raw, stats=stats)
            if c is None:
                continue
            if exact_dedup.is_duplicate(c):
                stats.dropped_exact_dedup += 1
                continue
            if minhash_dedup is not None and minhash_dedup.is_duplicate(c):
                stats.dropped_minhash_dedup += 1
                continue
            if decontam is not None:
                reason = decontam.is_contaminated(c)
                if reason == "sha1":
                    stats.dropped_decontam_sha1 += 1
                    continue
                if reason == "13gram":
                    stats.dropped_decontam_13gram += 1
                    continue
            cleaned_out.append(c)
        return cleaned_out

    cleaned_out = []
    for spec in mix_specs:
        target = max(1, int(max_docs * float(spec["weight"])))
        name = str(spec["name"])
        cstate = cursor_map.setdefault(
            name,
            {"exhausted": False, "file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
        )
        added = 0
        for row, next_cursor in _iter_source_rows_with_cursor(
            spec,
            cursor_state=cstate,
            hf_token=hf_token,
            prefetch_root=prefetch_root,
        ):
            cursor_map[name] = next_cursor
            raw_text = _pick_text_column(row)
            if raw_text is None:
                stats.seen += 1
                stats.dropped_empty += 1
                continue
            lang, lang_score = _extract_language(row)
            c = clean_nano_document(
                raw_text,
                stats=stats,
                language=lang,
                language_score=lang_score,
            )
            if c is None:
                continue
            if exact_dedup.is_duplicate(c):
                stats.dropped_exact_dedup += 1
                continue
            if minhash_dedup is not None and minhash_dedup.is_duplicate(c):
                stats.dropped_minhash_dedup += 1
                continue
            if decontam is not None:
                reason = decontam.is_contaminated(c)
                if reason == "sha1":
                    stats.dropped_decontam_sha1 += 1
                    continue
                if reason == "13gram":
                    stats.dropped_decontam_13gram += 1
                    continue
            cleaned_out.append(c)
            added += 1
            if added >= target or len(cleaned_out) >= max_docs:
                break
        if len(cleaned_out) >= max_docs:
            break
    return cleaned_out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefetch_root = out_dir / "_prefetch"
    prefetch_root.mkdir(parents=True, exist_ok=True)
    hf_token = _resolve_hf_token(args.hf_token)

    if args.hf_upload_repo:
        enable_hf_xet()

    stages = (
        ["tokenizer_sweep", "ablation", "midtrain", "anneal", "sft", "pref", "rl"]
        if args.stage == "all"
        else [args.stage]
    )

    stats = FilterStats()
    exact_dedup = ExactTextDeduplicator(algo="sha1")
    minhash_dedup = (
        BoundedMinHashDeduplicator(
            threshold=args.minhash_threshold,
            max_docs=args.minhash_max_docs,
            seed=args.seed,
        )
        if args.enable_minhash
        else None
    )

    mix_specs = build_pretrain_mix(
        fineweb_repo=args.fineweb_repo,
        dclm_repo=args.dclm_repo,
        cosmopedia_ratio=args.cosmopedia_ratio,
    )
    print(f"[nano_data] stage={args.stage} synthetic={args.synthetic_smoke} mix={mix_specs}")

    cursor_map: dict[str, dict[str, Any]] = {}
    if args.cursor_file and Path(args.cursor_file).exists():
        saved = load_pack_cursor(args.cursor_file)
        cursor_map = dict(saved.get("cursors") or {})
        print(f"[nano_data] Resumed cursor from {args.cursor_file}: {list(cursor_map.keys())}")
    elif args.hf_upload_repo and not args.no_resume_from_hf:
        remote_cursor_path = default_remote_cursor_path(args.hf_path_prefix, stage=args.stage)
        try:
            rstate = load_hf_resume_state(
                repo_id=args.hf_upload_repo,
                path_prefix=args.hf_path_prefix,
                stage=args.stage,
                token=hf_token,
                remote_cursor_path=remote_cursor_path,
            )
            if rstate and rstate.get("cursor"):
                cursor_map = dict(rstate["cursor"].get("cursors") or {})
                print(f"[nano_data] Resumed HF cursor {remote_cursor_path}")
        except Exception as exc:
            print(f"[nano_data] No remote HF cursor found ({exc}); starting fresh.")

    # Always prepare RL prompts early so decontamination protects them.
    rl_prompts = _load_rl_prompts(
        hf_token=hf_token,
        max_prompts=args.rl_max_prompts,
        synthetic_smoke=args.synthetic_smoke,
    )

    # Sample and clean val_docs FIRST (capped by raw UTF-8 bytes / max docs before tokenization).
    val_candidates = _sample_and_clean_pretrain_docs(
        mix_specs=mix_specs,
        max_docs=max(4, args.val_max_docs),
        hf_token=hf_token,
        prefetch_root=prefetch_root,
        stats=stats,
        exact_dedup=exact_dedup,
        minhash_dedup=minhash_dedup,
        decontam=None,
        cursor_map=cursor_map,
        synthetic_smoke=args.synthetic_smoke,
        seed=args.seed + 7,
        synthetic_prefix="val",
    )
    val_docs: list[str] = []
    val_bytes_acc = 0
    for d in val_candidates:
        db = len(d.encode("utf-8"))
        if val_docs and args.val_target_bytes > 0 and (val_bytes_acc + db) > args.val_target_bytes:
            break
        val_docs.append(d)
        val_bytes_acc += db

    # Wired decontamination: ALWAYS include val_docs, rl_prompts, and --eval-jsonl.
    decontam = Decontaminator(
        eval_texts=[*val_docs, *(r["question"] for r in rl_prompts)],
        eval_jsonl=args.eval_jsonl,
        ngram_size=13,
    )

    # Tokenizer training / sweep / ablation stages.
    tok_bpe_dir = out_dir / "tokenizer_bpe"
    tok_sp_dir = out_dir / "tokenizer_superbpe"
    eos_id = 0
    vocab_actual = int(args.vocab_size)

    if any(s in stages for s in ("tokenizer_sweep", "ablation", "pretrain")):
        tok_train_docs = _sample_and_clean_pretrain_docs(
            mix_specs=mix_specs,
            max_docs=max(16, args.tokenizer_train_docs),
            hf_token=hf_token,
            prefetch_root=prefetch_root,
            stats=stats,
            exact_dedup=exact_dedup,
            minhash_dedup=minhash_dedup,
            decontam=decontam,
            cursor_map=cursor_map,
            synthetic_smoke=args.synthetic_smoke,
            seed=args.seed + 19,
        )

        if "tokenizer_sweep" in stages:
            sweep = run_tokenizer_sweep(
                tok_train_docs,
                val_docs,
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                output_json=out_dir / "tokenizer_sweep.json",
                output_dir=out_dir / "tokenizers_sweep",
            )
            print(f"[nano_data] Saved tokenizer sweep to {out_dir / 'tokenizer_sweep.json'}")

        if any(s in stages for s in ("ablation", "pretrain")):
            bpe_tok = build_qna_bpe_tokenizer(
                tok_train_docs,
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                output_dir=tok_bpe_dir,
            )
            sp_tok = build_qna_superbpe_tokenizer(
                tok_train_docs,
                vocab_size=args.vocab_size,
                stage1_ratio=args.stage1_ratio,
                min_frequency=args.min_frequency,
                output_dir=tok_sp_dir,
            )
            sp_ids = validate_qna_tokenizer(sp_tok)
            eos_id = int(sp_tok.eos_token_id)
            vocab_actual = len(sp_tok)
            print(f"[nano_data] Built BPE ({len(bpe_tok)}) & SuperBPE ({len(sp_tok)}), eos_id={eos_id}")

            # Critical byte-parity validation shards (NO max_tokens truncation!).
            val_meta = pack_validation_parity(
                val_docs,
                output_dir=out_dir,
                bpe_tok_dir=tok_bpe_dir,
                superbpe_tok_dir=tok_sp_dir,
                bpe_vocab_size=len(bpe_tok),
                superbpe_vocab_size=len(sp_tok),
                eos_id=eos_id,
                workers=args.workers,
            )
            print(f"[nano_data] val_meta.json: {json.dumps(val_meta, sort_keys=True)}")

            # Pack train shards (for ablation pack BOTH BPE & SuperBPE on identical cleaned docs).
            train_docs = (
                tok_train_docs
                if args.synthetic_smoke
                else _sample_and_clean_pretrain_docs(
                    mix_specs=mix_specs,
                    max_docs=max(32, args.target_tokens // 100),
                    hf_token=hf_token,
                    prefetch_root=prefetch_root,
                    stats=stats,
                    exact_dedup=exact_dedup,
                    minhash_dedup=minhash_dedup,
                    decontam=decontam,
                    cursor_map=cursor_map,
                    synthetic_smoke=False,
                    seed=args.seed + 31,
                )
            )

            uploader: AsyncShardBatchUploader | None = None
            if args.hf_upload_repo:
                uploader = AsyncShardBatchUploader(maxsize=1)

            def _pack_train_arm(arm_name: str, tok_dir: Path, v_size: int) -> PackedShardSummary:
                arm_out = out_dir / arm_name / "train"
                encoded = _encode_docs_batched(
                    train_docs, tokenizer_dir=tok_dir, eos_id=eos_id, workers=args.workers
                )

                def _on_batch(manifests: list[Path], next_idx: int, b_tok: int, b_docs: int) -> None:
                    cursor_payload = {
                        "stage": args.stage,
                        "arm": arm_name,
                        "next_shard_index": next_idx,
                        "cursors": cursor_map,
                        "filter_stats": stats.to_dict(),
                    }
                    if args.cursor_file:
                        save_pack_cursor(args.cursor_file, cursor_payload)
                    if uploader is not None and args.hf_upload_repo:
                        uploader.submit(
                            manifest_paths=manifests,
                            repo_id=args.hf_upload_repo,
                            path_prefix=f"{args.hf_path_prefix}/{arm_name}/train",
                            token=hf_token,
                            compress=(args.compress == "zstd"),
                            zstd_level=args.zstd_level,
                            stage=args.stage,
                            next_shard_index=next_idx,
                            cursor_payload=cursor_payload,
                        )

                return pack_token_documents_to_shards(
                    encoded,
                    arm_out,
                    vocab_size=v_size,
                    token_dtype="uint16",
                    shard_prefix="train",
                    shard_tokens=args.shard_tokens,
                    max_total_tokens=args.target_tokens,
                    stage=args.stage,
                    flush_every_shards=args.flush_every_shards if uploader else None,
                    flush_interval_seconds=args.flush_interval_seconds if uploader else None,
                    on_shard_batch=_on_batch if (uploader or args.cursor_file) else None,
                )

            if "ablation" in stages:
                _pack_train_arm("shards_bpe", tok_bpe_dir, len(bpe_tok))
            _pack_train_arm("shards_superbpe", tok_sp_dir, vocab_actual)

            if uploader is not None:
                uploader.close()

    if "midtrain" in stages:
        mt_docs, mt_licenses = _iter_midtrain_docs(
            hf_token=hf_token,
            max_docs=args.midtrain_max_docs,
            synthetic_smoke=args.synthetic_smoke,
        )
        mt_dir = out_dir / "midtrain"
        mt_dir.mkdir(parents=True, exist_ok=True)
        (mt_dir / "midtrain_manifest.json").write_text(
            json.dumps({"doc_count": len(mt_docs), "licenses": mt_licenses}, indent=2) + "\n",
            encoding="utf-8",
        )
        with (mt_dir / "midtrain_docs.jsonl").open("w", encoding="utf-8") as fh:
            for d in mt_docs:
                fh.write(json.dumps({"text": d}) + "\n")

    if "anneal" in stages:
        an_docs, an_licenses = _iter_anneal_docs(
            hf_token=hf_token,
            max_docs=args.midtrain_max_docs,
            synthetic_smoke=args.synthetic_smoke,
        )
        an_dir = out_dir / "anneal"
        an_dir.mkdir(parents=True, exist_ok=True)
        (an_dir / "anneal_manifest.json").write_text(
            json.dumps({"doc_count": len(an_docs), "licenses": an_licenses}, indent=2) + "\n",
            encoding="utf-8",
        )
        with (an_dir / "anneal_docs.jsonl").open("w", encoding="utf-8") as fh:
            for d in an_docs:
                fh.write(json.dumps({"text": d}) + "\n")

    if "sft" in stages:
        sft_rows = _load_sft_rows(
            hf_token=hf_token,
            max_rows=args.sft_max_rows,
            synthetic_smoke=args.synthetic_smoke,
            decontam=decontam,
            stats=stats,
        )
        sft_dir = out_dir / "sft"
        sft_dir.mkdir(parents=True, exist_ok=True)
        with (sft_dir / "sft.jsonl").open("w", encoding="utf-8") as fh:
            for r in sft_rows:
                fh.write(json.dumps(r) + "\n")

    if "pref" in stages:
        pref_rows = _load_pref_rows(
            hf_token=hf_token,
            max_rows=args.pref_max_rows,
            synthetic_smoke=args.synthetic_smoke,
            extra_jsonl=args.pref_jsonl,
        )
        pref_dir = out_dir / "pref"
        pref_dir.mkdir(parents=True, exist_ok=True)
        with (pref_dir / "pref.jsonl").open("w", encoding="utf-8") as fh:
            for r in pref_rows:
                fh.write(json.dumps(r) + "\n")

    if "rl" in stages:
        rl_dir = out_dir / "rl"
        rl_dir.mkdir(parents=True, exist_ok=True)
        with (rl_dir / "rl_prompts.jsonl").open("w", encoding="utf-8") as fh:
            for r in rl_prompts:
                fh.write(json.dumps(r) + "\n")

    filter_stats_payload = stats.to_dict()
    (out_dir / "filter_stats.json").write_text(
        json.dumps(filter_stats_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[nano_data] filter_stats: {json.dumps(filter_stats_payload, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
