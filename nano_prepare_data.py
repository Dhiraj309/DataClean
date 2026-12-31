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
import math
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

from nano_config import load_nano_config, save_resolved_config
from nano_logging import (
    HeartbeatMonitor,
    PeriodicProgress,
    flush_and_close_file_handler,
    get_peak_rss_mb,
    log_stage,
    redact_text,
    setup_nano_logging,
    stage_scope,
)
from nano_scrubber import (
    BoundedMinHashDeduplicator,
    Decontaminator,
    ExactTextDeduplicator,
    FilterStats,
    clean_nano_document,
    text_dedup_hash,
)
from qna_parquet_stream import QnaParquetDomainReader, SingleFilePrefetcher, discover_source_parquet_files
from qna_scrubber import (
    is_allowed_smoltalk2_split,
    strip_think_blocks,
)
from qna_shard_writer import (
    AsyncShardBatchUploader,
    PackedShardSummary,
    compress_file_zstd,
    default_remote_cursor_path,
    enable_hf_xet,
    load_hf_resume_state,
    load_pack_cursor,
    pack_token_documents_to_shards,
    save_pack_cursor,
    write_packed_binary_shard,
)
from qna_superbpe import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    QNA_SPECIAL_TOKENS,
    QNA_V2_SPECIAL_TOKENS,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
    build_qna_superbpe_v2_tokenizer,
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


def _row_passes_filters(
    row: Mapping[str, Any],
    filters: Sequence[Mapping[str, Any]] | None,
) -> tuple[bool, str | None]:
    """Evaluate config-driven row filters; return ``(passed, reason_or_none)``.

    Reasons: ``'missing_field'`` when a filter column is absent/None/empty-list,
    or ``'filtered_out'`` when the predicate evaluates False.
    Supports numeric list aggregation (``mean``/``max``/``min``) for fields
    such as ``finepdfs-edu``'s ``fw_edu_scores``.
    """
    if not filters:
        return True, None
    for flt in filters:
        col = str(flt["column"])
        op = str(flt["op"])
        target = flt["value"]
        agg = str(flt.get("agg") or "mean")
        if col not in row or row[col] is None:
            return False, "missing_field"
        val = row[col]
        if isinstance(val, (list, tuple)):
            nums = [
                float(x)
                for x in val
                if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
            ]
            if not nums:
                return False, "missing_field"
            if agg == "max":
                val = max(nums)
            elif agg == "min":
                val = min(nums)
            else:
                val = sum(nums) / len(nums)
        if op == "==":
            ok = val == target
        elif op == "!=":
            ok = val != target
        elif op in (">=", ">", "<=", "<"):
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                return False, "missing_field"
            fv, ft = float(val), float(target)
            if op == ">=":
                ok = fv >= ft
            elif op == ">":
                ok = fv > ft
            elif op == "<=":
                ok = fv <= ft
            else:
                ok = fv < ft
        else:
            raise ValueError(f"Unsupported filter op: {op!r}")
        if not ok:
            return False, "filtered_out"
    return True, None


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
    prefetcher: SingleFilePrefetcher | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield ``(row_dict, cursor_snapshot)`` using O(1) Parquet stream with HF fallback."""
    repo_id = str(spec["repo_id"])
    path_prefix = spec.get("path_prefix")
    source_name = str(spec["name"])
    cfg = spec.get("config")
    split = str(spec.get("split") or "train")
    text_col = str(spec.get("text_column") or "").strip()
    text_columns = [text_col] if text_col else ["text", "content", "document", "passage"]
    for flt in (spec.get("filters") or ()):
        fcol = str(flt.get("column") or "").strip()
        if fcol and fcol not in text_columns:
            text_columns.append(fcol)

    resolved_revision: str | None = None
    entries: list[Any] = []
    try:
        resolved_revision, entries = discover_source_parquet_files(
            repo_id,
            config_name=cfg,
            data_dir=path_prefix,
            split=split,
            token=hf_token,
        )
    except TypeError:
        raise
    except Exception as exc:
        if repo_id == DEFAULT_FINEWEB_REPO:
            log_stage(
                "STREAM",
                f"Falling back from {DEFAULT_FINEWEB_REPO} to {FALLBACK_FINEWEB_REPO}/{FALLBACK_FINEWEB_CONFIG}: {exc}",
            )
            repo_id = FALLBACK_FINEWEB_REPO
            cfg = FALLBACK_FINEWEB_CONFIG
            path_prefix = "sample/100BT"
            try:
                resolved_revision, entries = discover_source_parquet_files(
                    repo_id,
                    config_name=cfg,
                    data_dir=path_prefix,
                    split=split,
                    token=hf_token,
                )
            except TypeError:
                raise
            except Exception as exc2:
                log_stage("STREAM", f"Fallback Parquet discovery failed for {repo_id}: {exc2}")
        else:
            log_stage("STREAM", f"Parquet discovery failed for {repo_id}: {exc}")

    if entries:
        s_idx = spec.get("start_file_idx")
        e_idx = spec.get("end_file_idx")
        if s_idx is not None or e_idx is not None:
            entries = entries[int(s_idx or 0) : (int(e_idx) if e_idx is not None else None)]
        if bool(spec.get("reverse_files", False)):
            entries = list(reversed(entries))
        assert "/" in repo_id, (
            f"QnaParquetDomainReader requires 'namespace/name' repo_id, got {repo_id!r} "
            f"(resolved_revision={resolved_revision!r})."
        )
        log_stage(
            "STREAM",
            f"Parquet discovered source={source_name} repo_id={repo_id} "
            f"revision={resolved_revision} files={len(entries)}",
        )
        pf = prefetcher if prefetcher is not None else SingleFilePrefetcher(prefetch_root, hf_token)
        reader = QnaParquetDomainReader(
            source_key=source_name,
            repo_id=repo_id,
            files=entries,
            text_columns=text_columns,
            format_messages=False,
            cursor=dict(cursor_state),
            batch_size=batch_size,
            prefetcher=pf,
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
    if bool(spec.get("reverse_files", False)) or spec.get("start_file_idx") is not None or spec.get("end_file_idx") is not None:
        log_stage(
            "STREAM",
            f"WARNING source={source_name} fell back to datasets streaming; "
            f"reverse_files/file_idx slicing is only enforced on the Parquet path.",
        )
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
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
    p = argparse.ArgumentParser(
        description="Config-driven single-owner nano data pipeline (DataClean)."
    )
    p.add_argument("--config", required=True, help="Path to strict YAML config file.")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dotted YAML override, e.g. run.stage=tokenizer_sweep or sources[2].weight=0.0",
    )
    p.add_argument(
        "--log-level",
        dest="log_level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Optional override for run.log_level (persisted in run_config.resolved.yaml).",
    )
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run offline using synthetic prose while still enforcing the YAML schema.",
    )
    p.add_argument(
        "--domain-probe",
        type=int,
        default=0,
        help="Stream N rows per source, report filter pass rate & bytes/token, and exit without packing.",
    )
    p.add_argument(
        "--train-tokenizer-only",
        action="store_true",
        help="Sample tokenizer.train_docs across configured sources, train & save tokenizer only, and exit without packing or uploading.",
    )
    return p.parse_args(argv)


def _clean_doc_from_config(
    raw_text: str,
    scrubber_cfg: Mapping[str, Any],
    *,
    stats: FilterStats,
    language: str | None = None,
    language_score: float | None = None,
) -> str | None:
    english_filter = bool(scrubber_cfg["english_filter"])
    return clean_nano_document(
        raw_text,
        stats=stats,
        min_chars=int(scrubber_cfg["min_chars"]),
        max_chars=int(scrubber_cfg["max_chars"]),
        drop_overlong=bool(scrubber_cfg.get("drop_overlong", False)),
        max_dup_line_ratio=float(scrubber_cfg["max_dup_line_ratio"]),
        max_rep_5gram_ratio=float(scrubber_cfg["max_rep_5gram_ratio"]),
        min_english_score=float(scrubber_cfg.get("min_english_score", 0.80)) if english_filter else 0.0,
        language=language if english_filter else None,
        language_score=language_score if english_filter else None,
        enable_ftfy=(scrubber_cfg["repair_mojibake"] == "conditional_ftfy"),
        enable_html_strip=bool(scrubber_cfg["strip_html"]),
        enable_pii_redaction=bool(scrubber_cfg["redact_pii"]),
        enable_boilerplate_strip=bool(scrubber_cfg["strip_boilerplate"]),
    )


def _parse_variant_ratios(variants: Sequence[str], default_ratio: float) -> list[float]:
    ratios: list[float] = []
    for v in variants:
        if v == "bpe":
            continue
        if v == "superbpe":
            ratios.append(float(default_ratio))
        elif v.startswith("superbpe_"):
            ratios.append(float(v.split("_", 1)[1]))
    return ratios


def _format_scrub_summary(
    stats: FilterStats,
    *,
    exact_dedup: ExactTextDeduplicator | None = None,
    minhash_dedup: BoundedMinHashDeduplicator | None = None,
) -> str:
    kept_pct = (100.0 * stats.kept / stats.seen) if stats.seen > 0 else 0.0
    parts = [
        f"seen={stats.seen}",
        f"kept={stats.kept} ({kept_pct:.1f}%)",
        f"mojibake_repaired={stats.mojibake_repaired}",
        f"html_stripped={stats.html_stripped}",
        f"pii_redacted={stats.pii_redacted}",
    ]
    drops = {
        "empty": stats.dropped_empty,
        "short": stats.dropped_too_short,
        "long": stats.dropped_too_long,
        "bp_empty": stats.dropped_boilerplate_empty,
        "dup_lines": stats.dropped_dup_lines,
        "rep_5g": stats.dropped_rep_5gram,
        "non_en": stats.dropped_non_english,
        "exact_dedup": stats.dropped_exact_dedup,
        "minhash": stats.dropped_minhash_dedup,
        "dec_sha1": stats.dropped_decontam_sha1,
        "dec_13g": stats.dropped_decontam_13gram,
    }
    nonzero = [f"{k}={v}" for k, v in drops.items() if v > 0]
    if nonzero:
        parts.append("drops=" + ",".join(nonzero))
    if exact_dedup is not None:
        parts.append(f"exact_seen={len(exact_dedup)}")
    if minhash_dedup is not None:
        parts.append(f"minhash_docs={len(minhash_dedup._order)}")
    return " ".join(parts)


def _collect_final_upload_entries(
    *,
    out_dir: Path,
    path_prefix: str,
    meta_files: Sequence[Path],
    cursor_file: Path | None,
    stage: str,
    compress_zstd: bool = False,
    zstd_level: int = 3,
    tok_bpe_dir: Path | None = None,
    tok_sp_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """Build (local_path, path_in_repo) upload pairs for metadata, tokenizers, val shards, and cursor."""
    prefix = path_prefix.strip("/")
    entries: list[tuple[Path, str]] = []
    seen_remote: set[str] = set()

    def _add(local_path: Path, remote_path: str) -> None:
        if not local_path.is_file() or remote_path in seen_remote:
            return
        seen_remote.add(remote_path)
        entries.append((local_path, remote_path))

    for fp in meta_files:
        _add(Path(fp), f"{prefix}/{Path(fp).name}" if prefix else Path(fp).name)

    for rel_sub, src_dir in (
        ("tokenizer_bpe", tok_bpe_dir if tok_bpe_dir is not None else out_dir / "tokenizer_bpe"),
        ("tokenizer_superbpe", tok_sp_dir if tok_sp_dir is not None else out_dir / "tokenizer_superbpe"),
    ):
        if src_dir.is_dir():
            for fp in sorted(src_dir.iterdir()):
                if fp.is_file():
                    remote = f"{prefix}/{rel_sub}/{fp.name}" if prefix else f"{rel_sub}/{fp.name}"
                    _add(fp, remote)

    for val_rel in ("shards_bpe/val", "shards_superbpe/val"):
        val_dir = out_dir / val_rel
        if not val_dir.is_dir():
            continue
        for fp in sorted(val_dir.iterdir()):
            if not fp.is_file():
                continue
            upload_fp = fp
            if compress_zstd and (fp.name.endswith(".bin") or fp.name.endswith(".documents.u64")):
                zst_path = fp.with_name(f"{fp.name}.zst")
                if not zst_path.is_file():
                    compress_file_zstd(fp, zst_path, level=int(zstd_level))
                upload_fp = zst_path
            elif compress_zstd and fp.name.endswith(".zst"):
                upload_fp = fp
            remote = f"{prefix}/{val_rel}/{upload_fp.name}" if prefix else f"{val_rel}/{upload_fp.name}"
            _add(upload_fp, remote)

    if cursor_file is not None and cursor_file.is_file():
        # Exact path read by qna_shard_writer.load_hf_resume_state(hf_repo, path_prefix=..., stage=...).
        _add(cursor_file, default_remote_cursor_path(prefix, stage=stage))

    return entries


def _upload_metadata_files(
    *,
    repo_id: str,
    path_prefix: str,
    token: str | None,
    private: bool,
    files: Sequence[Path] = (),
    entries: Sequence[tuple[Path, str]] | None = None,
) -> None:
    from huggingface_hub import HfApi

    upload_pairs: list[tuple[Path, str]]
    if entries is not None:
        upload_pairs = [(Path(lp), rp) for lp, rp in entries if Path(lp).is_file()]
    else:
        upload_pairs = [
            (fp, f"{path_prefix.rstrip('/')}/{fp.name}") for fp in files if fp.is_file()
        ]
    total_bytes = sum(lp.stat().st_size for lp, _ in upload_pairs)
    total_mb = total_bytes / (1024.0 * 1024.0)
    t0 = time.monotonic()
    log_stage(
        "UPLOAD",
        f"START repo={repo_id} prefix={path_prefix} private={private} files={len(upload_pairs)} size={total_mb:.2f}MB",
    )
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for lp, remote_path in upload_pairs:
        ft0 = time.monotonic()
        fmb = lp.stat().st_size / (1024.0 * 1024.0)
        api.upload_file(
            path_or_fileobj=str(lp),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            commit_message=f"upload {remote_path}",
        )
        felapsed = max(1e-6, time.monotonic() - ft0)
        log_stage(
            "UPLOAD",
            f"uploaded path={remote_path} size={fmb:.2f}MB elapsed_s={felapsed:.2f} rate={fmb / felapsed:.2f}MB/s",
        )
    elapsed = max(1e-6, time.monotonic() - t0)
    log_stage(
        "UPLOAD",
        f"END repo={repo_id} files={len(upload_pairs)} size={total_mb:.2f}MB elapsed_s={elapsed:.2f} rate={total_mb / elapsed:.2f}MB/s",
    )


def _build_upload_kwargs(
    *,
    manifest_paths: Sequence[Path],
    hf_upload_repo: str | None,
    hf_path_prefix: str | None,
    hf_token: str | None,
    hf_private: bool,
    compress_zstd: bool,
    zstd_level: int,
    cursor_path: Path,
    stage: str,
    next_shard_index: int,
    total_tokens: int,
    total_documents: int,
    seen_documents: int,
    cursors: Mapping[str, Mapping[str, Any]],
    committed_shards: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build exact kwargs accepted by ``qna_shard_writer.upload_and_prune_shard_batch``."""
    payload: dict[str, Any] = {
        "manifest_paths": list(manifest_paths),
        "hf_upload_repo": hf_upload_repo,
        "hf_path_prefix": hf_path_prefix,
        "hf_token": hf_token,
        "hf_private": bool(hf_private),
        "prune_local": True,
        "compress": "zstd" if compress_zstd else "none",
        "zstd_level": int(zstd_level),
        "cursor_path": cursor_path,
        "remote_cursor_path": default_remote_cursor_path(hf_path_prefix, stage=stage),
        "stage": stage,
        "next_shard_index": int(next_shard_index),
        "total_tokens": int(total_tokens),
        "total_documents": int(total_documents),
        "seen_documents": int(seen_documents),
        "cursors": {k: dict(v) for k, v in cursors.items()},
    }
    if committed_shards is not None:
        payload["committed_shards"] = list(committed_shards)
    return payload


def _try_resume_pretrain_checkpoint_from_hf(
    *,
    hf_repo: str,
    path_prefix: str,
    stage: str,
    hf_token: str | None,
    out_dir: Path,
    want_bpe: bool,
    want_sp: bool,
    hf_api: Any = None,
    download_fn: Any = None,
) -> dict[str, Any] | None:
    """Check HF for an existing pre_train_ready checkpoint and per-arm train cursors.

    When found, downloads the locked tokenizers, ``val_meta.json``, and ``shards_*/val/``
    metadata into ``out_dir`` so post-crash runs skip tokenizer retraining and reuse
    identical token IDs and validation splits.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = hf_api if hf_api is not None else HfApi(token=hf_token)
    dl = download_fn if download_fn is not None else hf_hub_download
    prefix = path_prefix.strip("/")
    repo_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))

    def _p(rel: str) -> str:
        return f"{prefix}/{rel}" if prefix else rel

    # Require locked tokenizers + val_meta (when both arms exist) before skipping training.
    required: list[str] = []
    if want_bpe:
        required.append(_p("tokenizer_bpe/tokenizer.json"))
    if want_sp:
        required.append(_p("tokenizer_superbpe/tokenizer.json"))
    if want_bpe and want_sp:
        required.append(_p("val_meta.json"))
    if not required or not all(r in repo_files for r in required):
        return None

    def _fetch_into(remote_path: str, local_path: Path) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        cached = dl(
            repo_id=hf_repo,
            filename=remote_path,
            repo_type="dataset",
            token=hf_token,
        )
        cached_p = Path(cached)
        if cached_p.resolve() != local_path.resolve():
            local_path.write_bytes(cached_p.read_bytes())

    # Download locked tokenizers, val_meta.json, and val/ manifests.
    for sub in ("tokenizer_bpe", "tokenizer_superbpe"):
        if (sub == "tokenizer_bpe" and not want_bpe) or (sub == "tokenizer_superbpe" and not want_sp):
            continue
        sub_prefix = _p(sub) + "/"
        for rf in sorted(f for f in repo_files if f.startswith(sub_prefix)):
            _fetch_into(rf, out_dir / sub / rf[len(sub_prefix):])

    val_meta: dict[str, Any] | None = None
    vm_remote = _p("val_meta.json")
    if vm_remote in repo_files:
        vm_local = out_dir / "val_meta.json"
        _fetch_into(vm_remote, vm_local)
        val_meta = json.loads(vm_local.read_text(encoding="utf-8"))

    for val_rel in ("shards_bpe/val", "shards_superbpe/val"):
        if (val_rel.startswith("shards_bpe") and not want_bpe) or (val_rel.startswith("shards_superbpe") and not want_sp):
            continue
        vp = _p(val_rel) + "/"
        for rf in sorted(f for f in repo_files if f.startswith(vp)):
            _fetch_into(rf, out_dir / val_rel / rf[len(vp):])

    def _load_cursor_for_prefix(pref: str) -> dict[str, Any]:
        rc_path = default_remote_cursor_path(pref, stage=stage)
        if download_fn is not None:
            if rc_path not in repo_files:
                return {}
            cached = dl(repo_id=hf_repo, filename=rc_path, repo_type="dataset", token=hf_token)
            payload = json.loads(Path(cached).read_text(encoding="utf-8"))
            return {
                "next_shard_index": int(payload.get("next_shard_index", 0)),
                "total_tokens": int(payload.get("total_tokens", 0)),
                "total_documents": int(payload.get("total_documents", 0)),
                "cursors": dict(payload.get("cursors") or {}),
                "committed_shards": list(payload.get("committed_shards") or []),
                "remote_cursor_path": rc_path,
            }
        return load_hf_resume_state(
            hf_repo,
            path_prefix=pref,
            stage=stage,
            hf_token=hf_token,
            hf_api=api,
        )

    # Load final top-level cursor as baseline fallback.
    final_state: dict[str, Any] = {}
    try:
        final_state = _load_cursor_for_prefix(prefix)
    except TypeError:
        raise
    except Exception:
        final_state = {}

    arm_names: list[str] = []
    if want_bpe and stage == "ablation":
        arm_names.append("shards_bpe")
    if want_sp:
        arm_names.append("shards_superbpe")

    arm_states: dict[str, dict[str, Any]] = {}
    merged_cursors: dict[str, dict[str, Any]] = dict(final_state.get("cursors") or {})
    best_tok_seen = -1

    for arm_name in arm_names:
        arm_prefix = _p(f"{arm_name}/train")
        arm_state: dict[str, Any] = {}
        try:
            arm_state = _load_cursor_for_prefix(arm_prefix)
        except TypeError:
            raise
        except Exception:
            arm_state = {}

        # Prefer whichever cursor is further ahead (higher next_shard_index or total_tokens).
        chosen = arm_state
        if int(final_state.get("next_shard_index", 0)) > int(arm_state.get("next_shard_index", 0)):
            chosen = final_state
        a_next = int(chosen.get("next_shard_index", 0))
        a_tok = int(chosen.get("total_tokens", 0))
        a_docs = int(chosen.get("total_documents", 0))
        a_cursors = dict(chosen.get("cursors") or final_state.get("cursors") or {})
        a_committed = list(chosen.get("committed_shards") or [])
        arm_states[arm_name] = {
            "next_shard_index": a_next,
            "total_tokens": a_tok,
            "total_documents": a_docs,
            "cursors": a_cursors,
            "committed_shards": a_committed,
            "remote_cursor_path": chosen.get("remote_cursor_path") or default_remote_cursor_path(arm_prefix, stage=stage),
        }
        if a_cursors and a_tok >= best_tok_seen:
            best_tok_seen = a_tok
            merged_cursors = dict(a_cursors)

    return {
        "resumed": True,
        "val_meta": val_meta,
        "arm_states": arm_states,
        "cursors": merged_cursors,
    }


def _load_saved_tokenizer(load_dir: str | Path, *, expected_vocab_size: int | None = None) -> Any:
    """Load and validate a locked local tokenizer directory (no retraining)."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    target = Path(load_dir).expanduser().resolve()
    tok_json = target / "tokenizer.json"
    if not tok_json.is_file():
        raise FileNotFoundError(f"tokenizer.load_from missing tokenizer.json: {tok_json}")
    try:
        tok = AutoTokenizer.from_pretrained(str(target), use_fast=True)
    except Exception:
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tok_json))
    sp_meta = target / "qna_special_tokens.json"
    meta_obj: dict[str, Any] = {}
    if sp_meta.is_file():
        meta_obj = json.loads(sp_meta.read_text(encoding="utf-8"))
    tok_ver = str(meta_obj.get("tokenizer_version") or "v1")
    req_tokens = QNA_V2_SPECIAL_TOKENS if tok_ver == "v2" else None
    special_ids = validate_qna_tokenizer(tok, required_tokens=req_tokens)
    if len(tok) > 65535:
        raise ValueError(f"Loaded tokenizer vocab_size={len(tok)} exceeds uint16 max (65535).")
    if expected_vocab_size is not None and len(tok) > int(expected_vocab_size):
        raise ValueError(
            f"Loaded tokenizer vocab_size={len(tok)} exceeds configured vocab_size={expected_vocab_size}."
        )
    for st_name, st_id in special_ids.items():
        if not (0 <= int(st_id) < len(tok)):
            raise ValueError(f"Special token {st_name!r} ID {st_id} out of bounds for vocab_size={len(tok)}.")
    if meta_obj:
        for st_name, st_id in (meta_obj.get("special_tokens") or {}).items():
            if not (0 <= int(st_id) < 65536 and int(st_id) < len(tok)):
                raise ValueError(
                    f"qna_special_tokens.json token {st_name!r} ID {st_id} invalid for uint16/vocab={len(tok)}."
                )
    rt_sample = "Solve x + 2 >= 5 for real numbers; paragraph check."
    rt_ids = tok.encode(rt_sample, add_special_tokens=False)
    if any(i < 0 or i >= len(tok) for i in rt_ids):
        raise ValueError("Tokenizer encode produced out-of-range token ID.")
    if tok.decode(rt_ids, skip_special_tokens=False) != rt_sample:
        raise ValueError(f"Tokenizer round-trip mismatch on probe string: {rt_sample!r}")
    if expected_vocab_size is not None and len(tok) != int(expected_vocab_size):
        log_stage(
            "TOKENIZER",
            f"WARNING loaded vocab_size={len(tok)} != config vocab_size={expected_vocab_size}",
        )
    log_stage("TOKENIZER", f"LOADED path={target} vocab={len(tok)} eos_id={tok.eos_token_id}")
    return tok


def _iter_interleaved_clean_docs(
    *,
    mix_specs: Sequence[Mapping[str, Any]],
    scrubber_cfg: Mapping[str, Any],
    hf_token: str | None,
    prefetch_root: Path,
    stats: FilterStats,
    exact_dedup: ExactTextDeduplicator | None,
    minhash_dedup: BoundedMinHashDeduplicator | None,
    decontam: Decontaminator | None,
    cursor_map: dict[str, dict[str, Any]],
    synthetic_smoke: bool,
    seed: int = 42,
    synthetic_prefix: str = "pretrain",
    batch_size: int = 512,
    max_synthetic_docs: int | None = None,
    domain_stats: dict[str, dict[str, Any]] | None = None,
) -> Iterator[str]:
    """Yield cleaned, deduped, decontaminated docs via weighted round-robin interleaving."""
    def _accept_cleaned(c: str | None) -> str | None:
        if c is None:
            return None
        if exact_dedup is not None and exact_dedup.is_duplicate(c):
            stats.dropped_exact_dedup += 1
            return None
        if minhash_dedup is not None and minhash_dedup.is_duplicate(c):
            stats.dropped_minhash_dedup += 1
            return None
        if decontam is not None:
            reason = decontam.is_contaminated(c)
            if reason == "sha1":
                stats.dropped_decontam_sha1 += 1
                return None
            if reason == "13gram":
                stats.dropped_decontam_13gram += 1
                return None
        return c

    if synthetic_smoke:
        cap = int(max_synthetic_docs) if max_synthetic_docs is not None else 100_000
        raw_docs = _generate_synthetic_docs(cap, seed=seed, prefix=synthetic_prefix)
        for raw in raw_docs:
            c = _clean_doc_from_config(raw, scrubber_cfg, stats=stats)
            kept = _accept_cleaned(c)
            if kept is not None:
                yield kept
        return

    active_specs = [s for s in mix_specs if float(s.get("weight", 0.0)) > 0.0]
    if not active_specs:
        return
    prefetcher = SingleFilePrefetcher(prefetch_root, hf_token)
    iters: dict[str, Iterator[tuple[dict[str, Any], dict[str, Any]]]] = {}
    weights: dict[str, float] = {}
    text_cols: dict[str, str] = {}
    src_filters: dict[str, list[Mapping[str, Any]]] = {}
    counts: dict[str, int] = {}

    def _dstat(sname: str) -> dict[str, Any]:
        return domain_stats.setdefault(  # type: ignore[union-attr]
            sname,
            {
                "raw_docs": 0,
                "filtered_out": 0,
                "missing_filter_field": 0,
                "dedup_dropped": 0,
                "decontam_dropped": 0,
                "kept_docs": 0,
                "utf8_bytes": 0,
            },
        )

    for spec in active_specs:
        name = str(spec["name"])
        cstate = cursor_map.setdefault(
            name,
            {"exhausted": False, "file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
        )
        if cstate.get("exhausted"):
            continue
        iters[name] = _iter_source_rows_with_cursor(
            spec,
            cursor_state=cstate,
            hf_token=hf_token,
            prefetch_root=prefetch_root,
            batch_size=batch_size,
            prefetcher=prefetcher,
        )
        weights[name] = float(spec["weight"])
        text_cols[name] = str(spec.get("text_column") or "").strip()
        src_filters[name] = list(spec.get("filters") or ())
        counts[name] = 0
        log_stage(
            "STREAM",
            f"START source={name} repo={spec['repo_id']} config={spec.get('config')} split={spec.get('split')} "
            f"resume=file:{cstate.get('file_idx', 0)}/rg:{cstate.get('row_group', 0)}/row:{cstate.get('row_offset', 0)}",
        )

    while iters:
        # Deficit-weighted pick: source with smallest emitted / weight ratio.
        chosen = min(iters.keys(), key=lambda n: counts[n] / max(1e-9, weights[n]))
        try:
            row, next_cursor = next(iters[chosen])
        except StopIteration:
            log_stage("STREAM", f"END source={chosen} emitted={counts[chosen]}")
            cursor_map[chosen]["exhausted"] = True
            del iters[chosen]
            continue
        cursor_map[chosen] = next_cursor
        if domain_stats is not None:
            _dstat(chosen)["raw_docs"] += 1
        passed_flt, flt_reason = _row_passes_filters(row, src_filters.get(chosen))
        if not passed_flt:
            stats.seen += 1
            if flt_reason == "missing_field":
                stats.dropped_empty += 1
                if domain_stats is not None:
                    _dstat(chosen)["missing_filter_field"] += 1
            else:
                if domain_stats is not None:
                    _dstat(chosen)["filtered_out"] += 1
            continue
        tcol = text_cols[chosen]
        raw_text: str | None = None
        if tcol and isinstance(row.get(tcol), str) and row[tcol].strip():
            raw_text = row[tcol]
        else:
            raw_text = _pick_text_column(row)
        if raw_text is None:
            stats.seen += 1
            stats.dropped_empty += 1
            continue
        lang, lang_score = _extract_language(row)
        c = _clean_doc_from_config(
            raw_text,
            scrubber_cfg,
            stats=stats,
            language=lang,
            language_score=lang_score,
        )
        prev_dedup = stats.dropped_exact_dedup + stats.dropped_minhash_dedup
        prev_dec = stats.dropped_decontam_sha1 + stats.dropped_decontam_13gram
        kept = _accept_cleaned(c)
        if kept is None:
            if domain_stats is not None:
                if (stats.dropped_exact_dedup + stats.dropped_minhash_dedup) > prev_dedup:
                    _dstat(chosen)["dedup_dropped"] += 1
                elif (stats.dropped_decontam_sha1 + stats.dropped_decontam_13gram) > prev_dec:
                    _dstat(chosen)["decontam_dropped"] += 1
                else:
                    _dstat(chosen)["filtered_out"] += 1
            continue
        if domain_stats is not None:
            st = _dstat(chosen)
            st["kept_docs"] += 1
            st["utf8_bytes"] += len(kept.encode("utf-8"))
        counts[chosen] += 1
        yield kept


def _sample_and_clean_pretrain_docs(
    *,
    mix_specs: Sequence[Mapping[str, Any]],
    max_docs: int,
    scrubber_cfg: Mapping[str, Any],
    hf_token: str | None,
    prefetch_root: Path,
    stats: FilterStats,
    exact_dedup: ExactTextDeduplicator | None,
    minhash_dedup: BoundedMinHashDeduplicator | None,
    decontam: Decontaminator | None,
    cursor_map: dict[str, dict[str, Any]],
    synthetic_smoke: bool,
    seed: int = 42,
    synthetic_prefix: str = "pretrain",
    batch_size: int = 512,
    log_interval_seconds: float = 15.0,
) -> list[str]:
    """Collect up to ``max_docs`` cleaned, interleaved, deduped, decontaminated docs."""
    progress = PeriodicProgress("SCRUB", total=max_docs, unit="docs", interval_seconds=log_interval_seconds)
    out: list[str] = []
    for doc in _iter_interleaved_clean_docs(
        mix_specs=mix_specs,
        scrubber_cfg=scrubber_cfg,
        hf_token=hf_token,
        prefetch_root=prefetch_root,
        stats=stats,
        exact_dedup=exact_dedup,
        minhash_dedup=minhash_dedup,
        decontam=decontam,
        cursor_map=cursor_map,
        synthetic_smoke=synthetic_smoke,
        seed=seed,
        synthetic_prefix=synthetic_prefix,
        batch_size=batch_size,
        max_synthetic_docs=max_docs * 2 if synthetic_smoke else None,
    ):
        out.append(doc)
        progress.maybe_log(len(out), _format_scrub_summary(stats, exact_dedup=exact_dedup, minhash_dedup=minhash_dedup))
        if len(out) >= max_docs:
            break
    progress.maybe_log(len(out), _format_scrub_summary(stats, exact_dedup=exact_dedup, minhash_dedup=minhash_dedup), force=True)
    return out


class _IncrementalShardArm:
    """Bounded-RAM incremental uint16 explicit_v1 shard packer for one tokenizer arm."""

    def __init__(
        self,
        *,
        arm_name: str,
        tok_dir: Path,
        vocab_size: int,
        eos_id: int,
        output_dir: Path,
        token_dtype: str,
        shard_tokens: int,
        target_tokens: int,
        stage: str,
        workers: int,
        batch_size: int,
        compress_zstd: bool,
        zstd_level: int,
        flush_every_shards: int,
        flush_interval_seconds: float,
        cursor_file: Path,
        cursor_map: dict[str, dict[str, Any]],
        stats: FilterStats,
        hf_repo: str | None,
        hf_path_prefix: str,
        hf_token: str | None,
        hf_private: bool,
        uploader: AsyncShardBatchUploader | None,
        start_shard_index: int = 0,
        initial_tokens: int = 0,
        initial_documents: int = 0,
        committed_shards: list[dict[str, Any]] | None = None,
    ) -> None:
        self.arm_name = arm_name
        self.tok_dir = tok_dir
        self.vocab_size = int(vocab_size)
        self.eos_id = int(eos_id)
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.token_dtype = token_dtype
        self.shard_tokens = max(1, int(shard_tokens))
        self.target_tokens = max(1, int(target_tokens))
        self.stage = stage
        self.workers = max(1, int(workers))
        self.batch_size = max(1, int(batch_size))
        self.compress_zstd = bool(compress_zstd)
        self.zstd_level = int(zstd_level)
        self.flush_every_shards = max(1, int(flush_every_shards))
        self.flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self.cursor_file = cursor_file
        self.cursor_map = cursor_map
        self.stats = stats
        self.hf_repo = hf_repo
        self.hf_path_prefix = hf_path_prefix
        self.hf_token = hf_token
        self.hf_private = hf_private
        self.uploader = uploader

        self.total_tokens = int(initial_tokens)
        self.total_documents = int(initial_documents)
        self.shard_index = int(start_shard_index)
        self.manifest_paths: list[Path] = []
        self._committed_shards: list[dict[str, Any]] = list(committed_shards or [])
        self._buf_docs: list[list[int]] = []
        self._buf_tokens = 0
        self._pending_manifests: list[Path] = []
        self._last_flush_ts = time.monotonic()
        self._last_logged_committed = self.uploader.stats()[1] if self.uploader is not None else 0
        self._inflight_batches: list[tuple[int, int, str]] = []

    @property
    def done(self) -> bool:
        return self.total_tokens >= self.target_tokens

    def _flush_shard(self) -> None:
        if not self._buf_docs:
            return
        shard_id = f"train_{self.shard_index:05d}"
        mpath = write_packed_binary_shard(
            self._buf_docs,
            self.output_dir,
            shard_id=shard_id,
            vocab_size=self.vocab_size,
            token_dtype=self.token_dtype,
        )
        self.manifest_paths.append(mpath)
        self._pending_manifests.append(mpath)
        self.shard_index += 1
        self._buf_docs.clear()
        self._buf_tokens = 0
        now = time.monotonic()
        due_count = len(self._pending_manifests) >= self.flush_every_shards
        due_time = self.flush_interval_seconds > 0 and (now - self._last_flush_ts) >= self.flush_interval_seconds
        if due_count or due_time:
            self._flush_upload_batch()

    def _flush_upload_batch(self) -> None:
        if not self._pending_manifests:
            return
        batch = list(self._pending_manifests)
        self._pending_manifests.clear()
        self._last_flush_ts = time.monotonic()
        cursor_payload = {
            "stage": self.stage,
            "arm": self.arm_name,
            "next_shard_index": self.shard_index,
            "total_tokens": self.total_tokens,
            "total_documents": self.total_documents,
            "seen_documents": self.stats.seen,
            "cursors": self.cursor_map,
            "filter_stats": self.stats.to_dict(),
        }
        save_pack_cursor(self.cursor_file, cursor_payload)
        log_stage(
            "TRAIN_PACK",
            f"arm={self.arm_name} batch_ready next_shard={self.shard_index} "
            f"batch_shards={len(batch)} total_tokens={self.total_tokens}/{self.target_tokens}",
        )
        self._drain_completed_upload_logs()
        if self.uploader is not None and self.hf_repo:
            kw = _build_upload_kwargs(
                manifest_paths=batch,
                hf_upload_repo=self.hf_repo,
                hf_path_prefix=self.hf_path_prefix,
                hf_token=self.hf_token,
                hf_private=self.hf_private,
                compress_zstd=self.compress_zstd,
                zstd_level=self.zstd_level,
                cursor_path=self.cursor_file,
                stage=self.stage,
                next_shard_index=self.shard_index,
                total_tokens=self.total_tokens,
                total_documents=self.total_documents,
                seen_documents=self.stats.seen,
                cursors=self.cursor_map,
                committed_shards=self._committed_shards,
            )
            remote_cur = kw["remote_cursor_path"]
            log_stage(
                "UPLOAD",
                f"queued batch arm={self.arm_name} shards={len(batch)} total_tokens={self.total_tokens} "
                f"repo={self.hf_repo} prefix={self.hf_path_prefix} cursor={remote_cur}",
            )
            self.uploader.submit(**kw)
            self._inflight_batches.append((len(batch), self.total_tokens, str(remote_cur)))

    def _drain_completed_upload_logs(self) -> None:
        if self.uploader is None:
            return
        _, committed = self.uploader.stats()
        delta = committed - self._last_logged_committed
        if delta <= 0:
            return
        self._last_logged_committed = committed
        while self._inflight_batches and delta >= self._inflight_batches[0][0]:
            b_shards, b_tok, b_cur = self._inflight_batches.pop(0)
            delta -= b_shards
            log_stage(
                "UPLOAD",
                f"batch_uploaded arm={self.arm_name} shards={b_shards} "
                f"total_tokens={b_tok} cursor={b_cur}",
            )

    def feed_encoded_docs(self, encoded_docs: Sequence[list[int]]) -> None:
        for ids in encoded_docs:
            if self.done:
                return
            tok_len = len(ids)
            if tok_len == 0:
                continue
            self._buf_docs.append(ids)
            self._buf_tokens += tok_len
            self.total_tokens += tok_len
            self.total_documents += 1
            if self._buf_tokens >= self.shard_tokens:
                self._flush_shard()

    def finalize(self) -> PackedShardSummary:
        self._flush_shard()
        self._flush_upload_batch()
        return PackedShardSummary(
            stage=self.stage,
            output_dir=self.output_dir,
            manifest_paths=tuple(self.manifest_paths),
            total_tokens=self.total_tokens,
            total_documents=self.total_documents,
            has_sidecars=False,
            next_shard_index=self.shard_index,
        )


def _pack_train_arms_streaming(
    *,
    doc_stream: Iterable[str],
    arms: list[_IncrementalShardArm],
    chunk_docs: int,
    log_interval_seconds: float,
) -> dict[str, PackedShardSummary]:
    """Stream docs in bounded chunks, encoding only active (not-yet-done) arms."""
    from tokenizers import Tokenizer

    fast_toks = {
        arm.arm_name: Tokenizer.from_file(str(arm.tok_dir / "tokenizer.json"))
        for arm in arms
    }
    chunk_sz = max(64, int(chunk_docs))
    t0 = time.monotonic()
    last_log = t0
    chunks_seen = 0
    docs_seen = 0

    def _process_chunk(chunk: list[str]) -> None:
        nonlocal chunks_seen, docs_seen, last_log
        if not chunk:
            return
        chunks_seen += 1
        docs_seen += len(chunk)
        for arm in arms:
            if arm.done:
                continue
            ft = fast_toks[arm.arm_name]
            eos = arm.eos_id
            encs = ft.encode_batch(chunk, add_special_tokens=False)
            encoded_ids = [list(e.ids) + [eos] for e in encs]
            arm.feed_encoded_docs(encoded_ids)
        now = time.monotonic()
        if (now - last_log) >= log_interval_seconds:
            el = max(1e-6, now - t0)
            status = " ".join(
                f"{a.arm_name}={a.total_tokens}/{a.target_tokens}({100.0 * min(1.0, a.total_tokens / a.target_tokens):.1f}%)"
                for a in arms
            )
            log_stage("TRAIN_PACK", f"PROGRESS chunks={chunks_seen} docs={docs_seen} elapsed_s={el:.1f} {status}")
            last_log = now

    chunk_buf: list[str] = []
    for doc in doc_stream:
        if all(a.done for a in arms):
            break
        chunk_buf.append(doc)
        if len(chunk_buf) >= chunk_sz:
            _process_chunk(chunk_buf)
            chunk_buf.clear()
            if all(a.done for a in arms):
                break
    if chunk_buf and not all(a.done for a in arms):
        _process_chunk(chunk_buf)
        chunk_buf.clear()

    summaries: dict[str, PackedShardSummary] = {}
    el = max(1e-6, time.monotonic() - t0)
    for arm in arms:
        s = arm.finalize()
        summaries[arm.arm_name] = s
        pct = min(100.0, 100.0 * s.total_tokens / max(1, arm.target_tokens))
        log_stage(
            "TRAIN_PACK",
            f"arm={arm.arm_name} shards={len(s.manifest_paths)} tokens={s.total_tokens}/{arm.target_tokens} "
            f"({pct:.1f}%) docs={s.total_documents} rate={s.total_tokens / el:.0f}_tok/s",
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    run_t0 = time.monotonic()
    args = parse_args(argv)
    overrides = list(args.overrides or ())
    if args.log_level is not None:
        overrides.append(f"run.log_level={args.log_level}")

    cfg = load_nano_config(args.config, overrides=overrides)

    run_cfg = cfg["run"]
    sources_cfg = cfg["sources"]
    scrubber_cfg = cfg["scrubber"]
    dedup_cfg = cfg["dedup"]
    tok_cfg = cfg["tokenizer"]
    val_cfg = cfg["validation"]
    pack_cfg = cfg["packing"]
    upload_cfg = cfg["upload"]

    stage = str(run_cfg["stage"])
    seed = int(run_cfg["seed"])
    target_tokens = int(run_cfg["target_tokens"])
    workers = int(run_cfg["workers"]) if run_cfg.get("workers") else _default_worker_count()
    batch_size = int(run_cfg["batch_size"]) if run_cfg.get("batch_size") else 512
    log_level = str(run_cfg.get("log_level") or "INFO")
    log_interval = float(run_cfg.get("log_interval_seconds") or 15.0)

    out_dir = Path(str(run_cfg["output_dir"])).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefetch_root = out_dir / "_prefetch"
    prefetch_root.mkdir(parents=True, exist_ok=True)

    _, log_file_path = setup_nano_logging(
        out_dir,
        stage,
        log_level=log_level,
        log_interval_seconds=log_interval,
    )

    heartbeat = HeartbeatMonitor(out_dir, interval_seconds=log_interval)
    heartbeat.start()

    total_tokens_packed = 0
    val_bytes_match_summary: bool | None = None
    upload_enabled = False
    hf_repo = upload_cfg["hf_repo"]
    path_prefix = str(upload_cfg["path_prefix"])
    private = bool(upload_cfg["private"])
    token_env = str(upload_cfg["token_env"])
    hf_token = os.environ.get(token_env) or None
    meta_artifacts: list[Path] = []
    stats = FilterStats()

    try:
        with stage_scope("CONFIG", f"config={args.config} stage={stage}"):
            resolved_cfg_path = save_resolved_config(cfg, out_dir)
            meta_artifacts.append(resolved_cfg_path)
            upload_enabled = bool(hf_repo) and not bool(args.synthetic_smoke)
            redacted_overrides = [redact_text(o) for o in overrides]
            log_stage(
                "CONFIG",
                f"resolved={resolved_cfg_path} overrides={redacted_overrides} "
                f"seed={seed} output_dir={out_dir} workers={workers} batch_size={batch_size} "
                f"log_level={log_level} log_interval={log_interval}s log_file={log_file_path}",
            )
            src_desc = [
                f"{s['name']}:{s['repo_id']}@{s['weight']}(lic={s.get('license', 'n/a')})"
                for s in sources_cfg
            ]
            log_stage("CONFIG", f"sources={src_desc}")
            log_stage(
                "CONFIG",
                f"scrubber=nfc:{scrubber_cfg['unicode_norm']},mojibake:{scrubber_cfg['repair_mojibake']},"
                f"html:{scrubber_cfg['strip_html']},pii:{scrubber_cfg['redact_pii']},"
                f"bp:{scrubber_cfg['strip_boilerplate']},en:{scrubber_cfg['english_filter']} "
                f"dedup=exact:{dedup_cfg['exact_hash']},minhash:{dedup_cfg['minhash']},"
                f"decontam_13g:{dedup_cfg['decontam_13gram']} "
                f"upload=hf_repo:{hf_repo},prefix:{path_prefix},private:{private},enabled:{upload_enabled}",
            )

        if upload_enabled:
            enable_hf_xet()

        exact_dedup = ExactTextDeduplicator(algo="sha1") if bool(dedup_cfg["exact_hash"]) else None
        minhash_dedup = (
            BoundedMinHashDeduplicator(
                threshold=float(dedup_cfg.get("minhash_threshold", 0.80)),
                max_docs=int(dedup_cfg.get("minhash_max_docs", 100_000)),
                seed=seed,
            )
            if bool(dedup_cfg["minhash"])
            else None
        )

        cursor_map: dict[str, dict[str, Any]] = {}
        cursor_file = out_dir / f"{stage}_cursor.json"
        if cursor_file.exists():
            saved = load_pack_cursor(cursor_file)
            cursor_map = dict(saved.get("cursors") or {})
            log_stage("STREAM", f"Resumed local cursor={cursor_file} sources={list(cursor_map.keys())}")
        elif upload_enabled and hf_repo:
            try:
                rstate = load_hf_resume_state(
                    hf_repo,
                    path_prefix=path_prefix,
                    stage=stage,
                    hf_token=hf_token,
                )
                if rstate and rstate.get("cursors"):
                    cursor_map = dict(rstate["cursors"])
                    log_stage("STREAM", f"Resumed HF cursor={rstate.get('remote_cursor_path')}")
            except TypeError:
                raise
            except Exception as exc:
                log_stage("STREAM", f"No remote HF cursor found ({exc}); starting fresh.")

        decontam_enabled = bool(dedup_cfg["decontam_13gram"])
        eval_jsonl = dedup_cfg.get("eval_jsonl") or val_cfg.get("holdout_decontam_jsonl")
        domain_stats: dict[str, dict[str, Any]] = {}

        if args.domain_probe and args.domain_probe > 0:
            from tokenizers import Tokenizer
            tok_dir_probe = tok_cfg.get("load_from")
            probe_tok = Tokenizer.from_file(str(Path(tok_dir_probe) / "tokenizer.json")) if tok_dir_probe and Path(tok_dir_probe, "tokenizer.json").is_file() else None
            probe_n = int(args.domain_probe)
            probe_out: dict[str, Any] = {}
            for spec in sources_cfg:
                if float(spec.get("weight", 0.0)) <= 0.0:
                    continue
                sname = str(spec["name"])
                raw_c = passed_c = miss_c = flt_c = total_b = total_t = 0
                sample_toks: list[str] = []
                for row, _ in _iter_source_rows_with_cursor(
                    spec,
                    cursor_state={"file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
                    hf_token=hf_token,
                    prefetch_root=prefetch_root,
                    batch_size=min(256, probe_n * 2),
                ):
                    raw_c += 1
                    ok, rsn = _row_passes_filters(row, spec.get("filters"))
                    if not ok:
                        if rsn == "missing_field":
                            miss_c += 1
                        else:
                            flt_c += 1
                        if raw_c >= probe_n * 10:
                            break
                        continue
                    tcol = str(spec.get("text_column") or "text")
                    raw_txt = row.get(tcol) if isinstance(row.get(tcol), str) else _pick_text_column(row)
                    cleaned = _clean_doc_from_config(raw_txt or "", scrubber_cfg, stats=FilterStats())
                    if cleaned is None:
                        flt_c += 1
                        if raw_c >= probe_n * 10:
                            break
                        continue
                    passed_c += 1
                    total_b += len(cleaned.encode("utf-8"))
                    if probe_tok is not None:
                        enc = probe_tok.encode(cleaned, add_special_tokens=False)
                        total_t += len(enc.ids)
                        if not sample_toks:
                            sample_toks = enc.tokens[:20]
                    if passed_c >= probe_n or raw_c >= probe_n * 10:
                        break
                bpt = round(total_b / total_t, 4) if total_t > 0 else None
                probe_out[sname] = {
                    "raw_docs": raw_c,
                    "kept_docs": passed_c,
                    "filtered_out": flt_c,
                    "missing_filter_field": miss_c,
                    "pass_rate": round(passed_c / max(1, raw_c), 4),
                    "utf8_bytes": total_b,
                    "tokens": total_t,
                    "bytes_per_token": bpt,
                    "sample_tokens": sample_toks,
                }
                log_stage("PROBE", f"source={sname} {json.dumps(probe_out[sname])}")
            probe_path = out_dir / "domain_probe.json"
            probe_path.write_text(json.dumps(probe_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return 0

        if getattr(args, "train_tokenizer_only", False):
            tok_version = str(tok_cfg.get("version") or "v2")
            raw_target = tok_cfg.get("load_from")
            tok_target = (
                Path(raw_target).expanduser().resolve()
                if raw_target
                else (out_dir / ("tokenizer_superbpe_v2" if tok_version == "v2" else "tokenizer_superbpe")).resolve()
            )
            if tok_target.name == "tok_superbpe_1b":
                raise RuntimeError(
                    f"Refusing to overwrite protected v1 tokenizer directory: {tok_target}"
                )
            train_docs_n = int(tok_cfg["train_docs"])
            vocab_size = int(tok_cfg["vocab_size"])
            stage1_ratio = float(tok_cfg["stage1_ratio"])
            min_freq = int(tok_cfg["min_frequency"])
            seed = int(run_cfg["seed"])

            active_sources = [s for s in sources_cfg if float(s.get("weight", 0.0)) > 0.0]
            total_w = sum(float(s["weight"]) for s in active_sources)
            if total_w <= 0.0:
                raise ValueError("No enabled sources with positive weight for --train-tokenizer-only.")

            tok_docs: list[str] = []
            tok_source_counts: dict[str, int] = {}
            t_sample = time.monotonic()
            with stage_scope(
                "TOKENIZER_SAMPLE",
                f"version={tok_version} target_docs={train_docs_n} target_dir={tok_target}",
            ):
                if args.synthetic_smoke:
                    tok_docs = [
                        f"Document {i}: Solving x + {i % 97} >= 1234567 for real numbers.\n"
                        f"def f(x):\n    return x * 2 + {i % 13}\n"
                        f"The quick brown fox jumps over the lazy dog in 2026 (pi ~ 3.14159)."
                        for i in range(train_docs_n)
                    ]
                    tok_source_counts["synthetic"] = len(tok_docs)
                else:
                    remaining = train_docs_n
                    for idx, spec in enumerate(active_sources):
                        sname = str(spec["name"])
                        if idx == len(active_sources) - 1:
                            quota = remaining
                        else:
                            quota = max(1, int(round(train_docs_n * (float(spec["weight"]) / total_w))))
                            quota = min(quota, remaining)
                        remaining -= quota
                        kept = 0
                        raw_seen = 0
                        tcol = str(spec.get("text_column") or "text")
                        for row, _ in _iter_source_rows_with_cursor(
                            spec,
                            cursor_state={"file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
                            hf_token=hf_token,
                            prefetch_root=prefetch_root,
                            batch_size=min(512, max(64, quota)),
                        ):
                            raw_seen += 1
                            ok, _ = _row_passes_filters(row, spec.get("filters"))
                            if not ok:
                                continue
                            raw_txt = row.get(tcol) if isinstance(row.get(tcol), str) else _pick_text_column(row)
                            cleaned = _clean_doc_from_config(raw_txt or "", scrubber_cfg, stats=FilterStats())
                            if cleaned is None:
                                continue
                            tok_docs.append(cleaned)
                            kept += 1
                            if kept >= quota:
                                break
                        tok_source_counts[sname] = kept
                        log_stage(
                            "TOKENIZER_SAMPLE",
                            f"source={sname} kept={kept}/{quota} raw_seen={raw_seen}",
                        )
            log_stage(
                "TOKENIZER_SAMPLE",
                f"Sampled total_docs={len(tok_docs)} elapsed_s={time.monotonic() - t_sample:.2f} "
                f"counts={json.dumps(tok_source_counts)}",
            )

            t_train = time.monotonic()
            with stage_scope(
                "TOKENIZER_TRAIN",
                f"version={tok_version} vocab_size={vocab_size} stage1_ratio={stage1_ratio} out_dir={tok_target}",
            ):
                if tok_version == "v2":
                    trained_tok = build_qna_superbpe_v2_tokenizer(
                        tok_docs,
                        vocab_size=vocab_size,
                        stage1_ratio=stage1_ratio,
                        min_frequency=min_freq,
                        seed=seed,
                        output_dir=tok_target,
                    )
                    special_set = set(QNA_V2_SPECIAL_TOKENS)
                else:
                    trained_tok = build_qna_superbpe_tokenizer(
                        tok_docs,
                        vocab_size=vocab_size,
                        stage1_ratio=stage1_ratio,
                        min_frequency=min_freq,
                        seed=seed,
                        output_dir=tok_target,
                    )
                    special_set = set(QNA_SPECIAL_TOKENS)

            vocab_map = trained_tok.get_vocab()
            non_special_lens = [len(t) for t in vocab_map if t not in special_set]
            max_piece_bytes = max(non_special_lens, default=0)
            special_ids = [int(vocab_map[t]) for t in special_set if t in vocab_map]
            log_stage(
                "TOKENIZER",
                f"TRAIN_ONLY DONE version={tok_version} vocab={len(trained_tok)} "
                f"special_count={len(special_ids)} max_special_id={max(special_ids, default=-1)} "
                f"max_piece_bytes={max_piece_bytes} elapsed_s={time.monotonic() - t_train:.2f} "
                f"out_dir={tok_target}",
            )
            return 0

        if stage in {"tokenizer_sweep", "ablation", "pretrain"}:
            load_from = tok_cfg.get("load_from")
            want_bpe = "bpe" in list(tok_cfg["variants"])
            want_sp = any(v == "superbpe" or v.startswith("superbpe_") for v in list(tok_cfg["variants"]))
            resumed_from_hf = False
            pre_train_uploaded = False
            resumed_arm_states: dict[str, dict[str, Any]] = {}

            if stage in {"ablation", "pretrain"} and upload_enabled and hf_repo:
                try:
                    hf_ckpt = _try_resume_pretrain_checkpoint_from_hf(
                        hf_repo=hf_repo,
                        path_prefix=path_prefix,
                        stage=stage,
                        hf_token=hf_token,
                        out_dir=out_dir,
                        want_bpe=want_bpe,
                        want_sp=want_sp,
                    )
                except TypeError:
                    raise
                except Exception as exc:
                    log_stage("RESUME", f"HF pre_train_ready check failed ({exc}); starting fresh.")
                    hf_ckpt = None
                if hf_ckpt and hf_ckpt.get("resumed"):
                    resumed_from_hf = True
                    resumed_arm_states = dict(hf_ckpt.get("arm_states") or {})
                    if hf_ckpt.get("cursors"):
                        cursor_map = dict(hf_ckpt["cursors"])
                    vm = hf_ckpt.get("val_meta")
                    if vm is not None:
                        val_bytes_match_summary = bool(vm.get("val_bytes_match"))
                        meta_artifacts.append(out_dir / "val_meta.json")
                    log_stage(
                        "RESUME",
                        f"Loaded pre_train_ready checkpoint from hf_repo={hf_repo} prefix={path_prefix} "
                        f"val_bytes_match={val_bytes_match_summary} arms={list(resumed_arm_states.keys())}",
                    )

            val_docs: list[str] = []
            val_bytes_acc = 0
            tok_train_docs: list[str] = []
            decontam: Decontaminator | None = None

            if not resumed_from_hf:
                with stage_scope(
                    "SCRUB",
                    f"val_max_docs={val_cfg['max_docs']} tok_train_docs={0 if load_from else tok_cfg['train_docs']}",
                ):
                    val_candidates = _sample_and_clean_pretrain_docs(
                        mix_specs=sources_cfg,
                        max_docs=int(val_cfg["max_docs"]),
                        scrubber_cfg=scrubber_cfg,
                        hf_token=hf_token,
                        prefetch_root=prefetch_root,
                        stats=stats,
                        exact_dedup=exact_dedup,
                        minhash_dedup=minhash_dedup,
                        decontam=None,
                        cursor_map=cursor_map,
                        synthetic_smoke=args.synthetic_smoke,
                        seed=seed + 7,
                        synthetic_prefix="val",
                        batch_size=batch_size,
                        log_interval_seconds=log_interval,
                    )
                    val_docs: list[str] = []
                    val_bytes_acc = 0
                    target_val_bytes = int(val_cfg["target_bytes"])
                    for d in val_candidates:
                        db = len(d.encode("utf-8"))
                        if val_docs and (val_bytes_acc + db) > target_val_bytes:
                            break
                        val_docs.append(d)
                        val_bytes_acc += db

                    decontam = (
                        Decontaminator(
                            eval_texts=val_docs,
                            eval_jsonl=eval_jsonl,
                            ngram_size=13,
                        )
                        if decontam_enabled
                        else None
                    )

                    tok_train_docs: list[str] = []
                    if not load_from:
                        tok_train_docs = _sample_and_clean_pretrain_docs(
                            mix_specs=sources_cfg,
                            max_docs=int(tok_cfg["train_docs"]),
                            scrubber_cfg=scrubber_cfg,
                            hf_token=hf_token,
                            prefetch_root=prefetch_root,
                            stats=stats,
                            exact_dedup=exact_dedup,
                            minhash_dedup=minhash_dedup,
                            decontam=decontam,
                            cursor_map=cursor_map,
                            synthetic_smoke=args.synthetic_smoke,
                            seed=seed + 19,
                            batch_size=batch_size,
                            log_interval_seconds=log_interval,
                        )
                    log_stage(
                        "SCRUB",
                        f"val_docs={len(val_docs)} val_bytes={val_bytes_acc} tok_train_docs={len(tok_train_docs)} "
                        + _format_scrub_summary(stats, exact_dedup=exact_dedup, minhash_dedup=minhash_dedup),
                    )

            vocab_size = int(tok_cfg["vocab_size"])
            stage1_ratio = float(tok_cfg["stage1_ratio"])
            min_freq = int(tok_cfg["min_frequency"])
            variants = list(tok_cfg["variants"])

            if stage == "tokenizer_sweep":
                sweep_ratios = _parse_variant_ratios(variants, stage1_ratio) or [stage1_ratio]
                sweep_path = out_dir / "tokenizer_sweep.json"
                with stage_scope("TOKENIZER", f"mode=sweep variants={variants} vocab_size={vocab_size}"):
                    run_tokenizer_sweep(
                        tok_train_docs,
                        val_docs,
                        vocab_size=vocab_size,
                        min_frequency=min_freq,
                        stage1_ratios=sweep_ratios,
                        seed=seed,
                        output_json=sweep_path,
                        output_dir=out_dir / "tokenizers_sweep",
                    )
                    meta_artifacts.append(sweep_path)
                    log_stage("TOKENIZER", f"Saved sweep={sweep_path}")
            else:
                want_bpe = "bpe" in variants
                want_sp = any(v == "superbpe" or v.startswith("superbpe_") for v in variants)
                tok_bpe_dir = out_dir / "tokenizer_bpe"
                tok_sp_dir = out_dir / "tokenizer_superbpe"

                bpe_tok = None
                sp_tok = None
                with stage_scope("TOKENIZER", f"variants={variants} vocab_size={vocab_size} stage1_ratio={stage1_ratio} load_from={load_from} resumed={resumed_from_hf}"):
                    if resumed_from_hf:
                        if want_bpe:
                            bpe_tok = _load_saved_tokenizer(tok_bpe_dir, expected_vocab_size=vocab_size)
                        if want_sp:
                            sp_tok = _load_saved_tokenizer(tok_sp_dir, expected_vocab_size=vocab_size)
                    elif load_from:
                        loaded_tok = _load_saved_tokenizer(load_from, expected_vocab_size=vocab_size)
                        loaded_dir = Path(load_from).expanduser().resolve()
                        if want_sp:
                            sp_tok = loaded_tok
                            tok_sp_dir = loaded_dir
                        if want_bpe and sp_tok is None:
                            bpe_tok = loaded_tok
                            tok_bpe_dir = loaded_dir
                        elif want_bpe:
                            bpe_tok = loaded_tok
                            tok_bpe_dir = loaded_dir
                    else:
                        if want_bpe:
                            t_bpe = time.monotonic()
                            bpe_tok = build_qna_bpe_tokenizer(
                                tok_train_docs,
                                vocab_size=vocab_size,
                                min_frequency=min_freq,
                                output_dir=tok_bpe_dir,
                            )
                            log_stage(
                                "TOKENIZER",
                                f"variant=bpe vocab={len(bpe_tok)} elapsed_s={time.monotonic() - t_bpe:.2f} out_dir={tok_bpe_dir}",
                            )
                        if want_sp:
                            t_sp = time.monotonic()
                            sp_tok = build_qna_superbpe_tokenizer(
                                tok_train_docs,
                                vocab_size=vocab_size,
                                stage1_ratio=stage1_ratio,
                                min_frequency=min_freq,
                                seed=seed,
                                output_dir=tok_sp_dir,
                            )
                            validate_qna_tokenizer(sp_tok)
                            log_stage(
                                "TOKENIZER",
                                f"variant=superbpe vocab={len(sp_tok)} stage1_ratio={stage1_ratio} "
                                f"elapsed_s={time.monotonic() - t_sp:.2f} out_dir={tok_sp_dir}",
                            )

                ref_tok = sp_tok if sp_tok is not None else bpe_tok
                assert ref_tok is not None
                eos_id = int(ref_tok.eos_token_id)

                if not resumed_from_hf:
                    with stage_scope("VAL_PACK", f"val_docs={len(val_docs)} val_utf8_bytes={val_bytes_acc}"):
                        if bpe_tok is not None and sp_tok is not None:
                            val_meta = pack_validation_parity(
                                val_docs,
                                output_dir=out_dir,
                                bpe_tok_dir=tok_bpe_dir,
                                superbpe_tok_dir=tok_sp_dir,
                                bpe_vocab_size=len(bpe_tok),
                                superbpe_vocab_size=len(sp_tok),
                                eos_id=eos_id,
                                workers=workers,
                            )
                            val_bytes_match_summary = bool(val_meta["val_bytes_match"])
                            meta_artifacts.append(out_dir / "val_meta.json")
                            log_stage(
                                "VAL_PACK",
                                f"val_doc_count={val_meta['val_doc_count']} val_utf8_bytes={val_meta['val_utf8_bytes']} "
                                f"val_raw_sha1={val_meta['val_raw_sha1'][:12]} "
                                f"bpe_tok={val_meta['bpe_val_tokens']} bpe_bpt={val_meta['bpe_bytes_per_token']} "
                                f"sp_tok={val_meta['superbpe_val_tokens']} sp_bpt={val_meta['superbpe_bytes_per_token']} "
                                f"val_bytes_match={val_meta['val_bytes_match']}",
                            )
                        elif sp_tok is not None:
                            sp_val_ids = _encode_docs_batched(val_docs, tokenizer_dir=tok_sp_dir, eos_id=eos_id, workers=workers)
                            pack_token_documents_to_shards(
                                sp_val_ids,
                                out_dir / "shards_superbpe" / "val",
                                vocab_size=len(sp_tok),
                                token_dtype=str(pack_cfg["dtype"]),
                                shard_prefix="val",
                                shard_tokens=max(1, sum(len(x) for x in sp_val_ids) + 1),
                                max_total_tokens=None,
                                stage="val",
                            )
                    if upload_enabled and hf_repo:
                        early_entries = _collect_final_upload_entries(
                            out_dir=out_dir,
                            path_prefix=path_prefix,
                            meta_files=meta_artifacts,
                            cursor_file=None,
                            stage=stage,
                            compress_zstd=bool(pack_cfg["compress_zstd"]),
                            zstd_level=int(pack_cfg.get("zstd_level", 3)),
                            tok_bpe_dir=tok_bpe_dir,
                            tok_sp_dir=tok_sp_dir,
                        )
                        early_mb = sum(lp.stat().st_size for lp, _ in early_entries) / (1024.0 * 1024.0)
                        log_stage(
                            "UPLOAD",
                            f"checkpoint=pre_train_ready repo={hf_repo} prefix={path_prefix} "
                            f"files={len(early_entries)} size={early_mb:.2f}MB",
                        )
                        _upload_metadata_files(
                            repo_id=hf_repo,
                            path_prefix=path_prefix,
                            token=hf_token,
                            private=private,
                            entries=early_entries,
                        )
                        pre_train_uploaded = True

                uploader: AsyncShardBatchUploader | None = None
                if upload_enabled:
                    uploader = AsyncShardBatchUploader(maxsize=1)

                arms: list[_IncrementalShardArm] = []

                def _make_arm(arm_name: str, tok_dir_p: Path, v_size: int) -> _IncrementalShardArm:
                    st = resumed_arm_states.get(arm_name, {})
                    a_next = int(st.get("next_shard_index", 0))
                    a_tok = int(st.get("total_tokens", 0))
                    a_docs = int(st.get("total_documents", 0))
                    a_committed = list(st.get("committed_shards") or [])
                    if resumed_from_hf or a_next > 0 or a_tok > 0:
                        log_stage(
                            "RESUME",
                            f"arm={arm_name} next_shard={a_next} total_tokens={a_tok} "
                            f"cursors={st.get('cursors') or cursor_map}",
                        )
                    return _IncrementalShardArm(
                        arm_name=arm_name,
                        tok_dir=tok_dir_p,
                        vocab_size=v_size,
                        eos_id=eos_id,
                        output_dir=out_dir / arm_name / "train",
                        token_dtype=str(pack_cfg["dtype"]),
                        shard_tokens=int(pack_cfg["shard_tokens"]),
                        target_tokens=target_tokens,
                        stage=stage,
                        workers=workers,
                        batch_size=batch_size,
                        compress_zstd=bool(pack_cfg["compress_zstd"]),
                        zstd_level=int(pack_cfg.get("zstd_level", 3)),
                        flush_every_shards=int(pack_cfg["flush_every_shards"]),
                        flush_interval_seconds=float(pack_cfg["flush_interval_seconds"]),
                        cursor_file=cursor_file,
                        cursor_map=cursor_map,
                        stats=stats,
                        hf_repo=hf_repo,
                        hf_path_prefix=f"{path_prefix}/{arm_name}/train",
                        hf_token=hf_token,
                        hf_private=private,
                        uploader=uploader,
                        start_shard_index=a_next,
                        initial_tokens=a_tok,
                        initial_documents=a_docs,
                        committed_shards=a_committed,
                    )

                if bpe_tok is not None and stage == "ablation":
                    arms.append(_make_arm("shards_bpe", tok_bpe_dir, len(bpe_tok)))
                if sp_tok is not None:
                    arms.append(_make_arm("shards_superbpe", tok_sp_dir, len(sp_tok)))

                with stage_scope("TRAIN_PACK", f"target_tokens={target_tokens} shard_tokens={pack_cfg['shard_tokens']} dtype={pack_cfg['dtype']} arms={[a.arm_name for a in arms]}"):
                    chunk_docs = max(128, min(4096, batch_size * 4))
                    doc_stream: Iterable[str] = (
                        tok_train_docs
                        if (args.synthetic_smoke and tok_train_docs)
                        else _iter_interleaved_clean_docs(
                            mix_specs=sources_cfg,
                            scrubber_cfg=scrubber_cfg,
                            hf_token=hf_token,
                            prefetch_root=prefetch_root,
                            stats=stats,
                            exact_dedup=exact_dedup,
                            minhash_dedup=minhash_dedup,
                            decontam=decontam,
                            cursor_map=cursor_map,
                            synthetic_smoke=args.synthetic_smoke,
                            seed=seed + 31,
                            batch_size=batch_size,
                            max_synthetic_docs=2000 if args.synthetic_smoke else None,
                            domain_stats=domain_stats,
                        )
                    )
                    if str(pack_cfg["dtype"]) == "uint16":
                        for a_chk in arms:
                            if a_chk.vocab_size > 65535:
                                raise ValueError(f"uint16 overflow for {a_chk.arm_name}: vocab_size={a_chk.vocab_size}")
                    summaries = _pack_train_arms_streaming(
                        doc_stream=doc_stream,
                        arms=arms,
                        chunk_docs=chunk_docs,
                        log_interval_seconds=log_interval,
                    )
                    total_tokens_packed = sum(s.total_tokens for s in summaries.values())

                if uploader is not None:
                    uploader.close()
                    for arm in arms:
                        arm._drain_completed_upload_logs()

        elif stage == "midtrain":
            with stage_scope("TRAIN_PACK", "stage=midtrain"):
                mt_docs, mt_licenses = _iter_midtrain_docs(
                    hf_token=hf_token,
                    max_docs=int(run_cfg.get("max_docs") or 2000),
                    synthetic_smoke=args.synthetic_smoke,
                )
                mt_dir = out_dir / "midtrain"
                mt_dir.mkdir(parents=True, exist_ok=True)
                mt_manifest = mt_dir / "midtrain_manifest.json"
                mt_manifest.write_text(
                    json.dumps({"doc_count": len(mt_docs), "licenses": mt_licenses}, indent=2) + "\n",
                    encoding="utf-8",
                )
                with (mt_dir / "midtrain_docs.jsonl").open("w", encoding="utf-8") as fh:
                    for d in mt_docs:
                        fh.write(json.dumps({"text": d}) + "\n")
                meta_artifacts.append(mt_manifest)

        elif stage == "anneal":
            with stage_scope("TRAIN_PACK", "stage=anneal"):
                an_docs, an_licenses = _iter_anneal_docs(
                    hf_token=hf_token,
                    max_docs=int(run_cfg.get("max_docs") or 2000),
                    synthetic_smoke=args.synthetic_smoke,
                )
                an_dir = out_dir / "anneal"
                an_dir.mkdir(parents=True, exist_ok=True)
                an_manifest = an_dir / "anneal_manifest.json"
                an_manifest.write_text(
                    json.dumps({"doc_count": len(an_docs), "licenses": an_licenses}, indent=2) + "\n",
                    encoding="utf-8",
                )
                with (an_dir / "anneal_docs.jsonl").open("w", encoding="utf-8") as fh:
                    for d in an_docs:
                        fh.write(json.dumps({"text": d}) + "\n")
                meta_artifacts.append(an_manifest)

        elif stage == "sft":
            with stage_scope("TRAIN_PACK", "stage=sft"):
                rl_prompts = _load_rl_prompts(
                    hf_token=hf_token,
                    max_prompts=int(run_cfg.get("max_docs") or 1000),
                    synthetic_smoke=args.synthetic_smoke,
                )
                decontam = Decontaminator(
                    eval_texts=[r["question"] for r in rl_prompts],
                    eval_jsonl=eval_jsonl,
                    ngram_size=13,
                )
                sft_rows = _load_sft_rows(
                    hf_token=hf_token,
                    max_rows=int(run_cfg.get("max_docs") or 2000),
                    synthetic_smoke=args.synthetic_smoke,
                    decontam=decontam,
                    stats=stats,
                )
                sft_dir = out_dir / "sft"
                sft_dir.mkdir(parents=True, exist_ok=True)
                with (sft_dir / "sft.jsonl").open("w", encoding="utf-8") as fh:
                    for r in sft_rows:
                        fh.write(json.dumps(r) + "\n")

        elif stage == "pref":
            with stage_scope("TRAIN_PACK", "stage=pref"):
                pref_rows = _load_pref_rows(
                    hf_token=hf_token,
                    max_rows=int(run_cfg.get("max_docs") or 1000),
                    synthetic_smoke=args.synthetic_smoke,
                )
                pref_dir = out_dir / "pref"
                pref_dir.mkdir(parents=True, exist_ok=True)
                with (pref_dir / "pref.jsonl").open("w", encoding="utf-8") as fh:
                    for r in pref_rows:
                        fh.write(json.dumps(r) + "\n")

        elif stage == "rl":
            with stage_scope("TRAIN_PACK", "stage=rl"):
                rl_prompts = _load_rl_prompts(
                    hf_token=hf_token,
                    max_prompts=int(run_cfg.get("max_docs") or 1000),
                    synthetic_smoke=args.synthetic_smoke,
                )
                rl_dir = out_dir / "rl"
                rl_dir.mkdir(parents=True, exist_ok=True)
                with (rl_dir / "rl_prompts.jsonl").open("w", encoding="utf-8") as fh:
                    for r in rl_prompts:
                        fh.write(json.dumps(r) + "\n")

        if domain_stats:
            ds_path = out_dir / "domain_stats.json"
            ds_path.write_text(json.dumps(domain_stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            meta_artifacts.append(ds_path)
            log_stage("SUMMARY", f"domain_stats={json.dumps(domain_stats, sort_keys=True)}")

        filter_stats_path = out_dir / "filter_stats.json"
        filter_stats_payload = stats.to_dict()
        filter_stats_path.write_text(
            json.dumps(filter_stats_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        meta_artifacts.append(filter_stats_path)

        with stage_scope("SUMMARY"):
            total_elapsed = time.monotonic() - run_t0
            peak_rss = get_peak_rss_mb()
            rss_str = f"{peak_rss:.1f}MB" if peak_rss is not None else "n/a"
            artifact_groups = {
                "meta": [fp.name for fp in meta_artifacts],
                "tokenizer_bpe": (out_dir / "tokenizer_bpe").is_dir(),
                "tokenizer_superbpe": (out_dir / "tokenizer_superbpe").is_dir(),
                "shards_bpe_val": (out_dir / "shards_bpe" / "val").is_dir(),
                "shards_superbpe_val": (out_dir / "shards_superbpe" / "val").is_dir(),
                "remote_cursor": default_remote_cursor_path(path_prefix, stage=stage),
            }
            log_stage(
                "SUMMARY",
                f"stage={stage} total_elapsed_s={total_elapsed:.2f} peak_rss={rss_str} "
                f"kept={stats.kept}/{stats.seen} total_tokens_packed={total_tokens_packed} "
                f"val_bytes_match={val_bytes_match_summary} "
                f"artifacts={artifact_groups} log_file={log_file_path}",
            )

        if upload_enabled and hf_repo:
            flush_and_close_file_handler()
            skip_static = (
                stage in {"ablation", "pretrain"}
                and (locals().get("pre_train_uploaded", False) or locals().get("resumed_from_hf", False))
            )
            if skip_static:
                prefix_s = path_prefix.strip("/")
                final_entries: list[tuple[Path, str]] = [
                    (filter_stats_path, f"{prefix_s}/{filter_stats_path.name}" if prefix_s else filter_stats_path.name),
                    (log_file_path, f"{prefix_s}/{log_file_path.name}" if prefix_s else log_file_path.name),
                ]
                ds_file = out_dir / "domain_stats.json"
                if ds_file.is_file():
                    final_entries.append((ds_file, f"{prefix_s}/{ds_file.name}" if prefix_s else ds_file.name))
                if cursor_file.is_file():
                    final_entries.append((cursor_file, default_remote_cursor_path(prefix_s, stage=stage)))
                upload_entries = final_entries
            else:
                upload_entries = _collect_final_upload_entries(
                    out_dir=out_dir,
                    path_prefix=path_prefix,
                    meta_files=[*meta_artifacts, log_file_path],
                    cursor_file=cursor_file,
                    stage=stage,
                    compress_zstd=bool(pack_cfg["compress_zstd"]),
                    zstd_level=int(pack_cfg.get("zstd_level", 3)),
                )
            _upload_metadata_files(
                repo_id=hf_repo,
                path_prefix=path_prefix,
                token=hf_token,
                private=private,
                entries=upload_entries,
            )

        return 0
    finally:
        heartbeat.stop(timeout=2.0)


if __name__ == "__main__":
    raise SystemExit(main())
