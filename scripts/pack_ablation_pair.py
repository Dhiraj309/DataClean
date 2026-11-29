#!/usr/bin/env python3
"""Dual-tokenizer reasoning ablation generator for laugh-tok-8k vs SmolLM2-49k.

1. Streams clean reasoning-dense documents (FineWeb-Edu + Cosmopedia-v2 +
   StarCoder Python + FineMath-4plus) or reads a local JSONL/TXT corpus.
2. Enforces exact SHA-256 deduplication across three disjoint partitions:
   - tokenizer_train: trains custom Rust BPE tokenizer (`laugh_tok`) -> `tokenizer/`
   - eval: materializes raw `eval/heldout_val.txt` and packs every doc twice into
     `eval/heldout_val_8k.bin`, `eval/heldout_val_49k.bin`, and `eval/eval_manifest.json`
   - stage1: packs the exact same shuffled documents twice into `stage1_8k/`
     (vocab_size=8192) and `stage1_49k/` (vocab_size=49152) using strict
     TrainLM `packed_binary_shard_v1` manifests (`header_bytes=0`, `uint16`).
"""
from __future__ import annotations

import os

# Guard against libtpu.so autoloading or MDS probing on CPU-only / Cloud TPU VMs
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import argparse
import hashlib
import io
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Iterator

import numpy as np
import pyarrow.parquet as pq
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import laugh_tok  # noqa: E402
from smol_pipeline import accepts, load_config, normalize_row  # noqa: E402
from smol_stream_pack import (  # noqa: E402
    DomainBatchReader,
    SingleFilePrefetcher,
    atomic_write_json,
    build_explicit_v1_manifest,
    choose_deficit_domain,
    discover_source_files,
)

DEFAULT_CONFIG = REPO_ROOT / "configs" / "smol" / "ablation_tiny_reasoning.yaml"

_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "huggingface_hub",
    "datasets",
    "fsspec",
    "urllib3",
    "transformers",
)


def _configure_runtime_logging() -> None:
    """Silence verbose HTTP/HF info logs so live packing heartbeats remain readable."""
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


_configure_runtime_logging()


def _log(msg: str) -> None:
    print(msg, flush=True)


def _format_eta(elapsed_s: float, done: int, total: int) -> str:
    if done <= 0 or total <= done or elapsed_s <= 0:
        return "00:00"
    rate = done / elapsed_s
    rem_s = max(0.0, (total - done) / rate)
    mins, secs = divmod(int(rem_s), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:d}h{mins:02d}m"
    return f"{mins:02d}m{secs:02d}s"


def _doc_digest(text: str) -> bytes:
    return hashlib.sha256(text.encode("utf-8")).digest()


def _iter_local_corpus(path: Path) -> Iterator[str]:
    if path.is_dir():
        files = sorted(
            p
            for p in path.rglob("*")
            if p.is_file()
            and (
                p.suffix in {".txt", ".jsonl", ".parquet"}
                or p.name.endswith(".jsonl.zst")
            )
        )
    else:
        files = [path]

    if not files:
        raise FileNotFoundError(f"No readable .jsonl/.jsonl.zst/.parquet/.txt files in {path}")

    for file_path in files:
        name = file_path.name.lower()
        if name.endswith(".jsonl.zst"):
            dctx = zstd.ZstdDecompressor()
            with file_path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                for line in text_stream:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content") or ""
                    if isinstance(text, str) and text.strip():
                        yield text
        elif name.endswith(".jsonl"):
            with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content") or ""
                    if isinstance(text, str) and text.strip():
                        yield text
        elif name.endswith(".parquet"):
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=1024):
                cols = batch.column_names
                text_col = "text" if "text" in cols else ("content" if "content" in cols else None)
                if text_col is None:
                    continue
                for val in batch.column(text_col).to_pylist():
                    if isinstance(val, str) and val.strip():
                        yield val
        else:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            for block in raw.split("\n\n"):
                if block.strip():
                    yield block


def _iter_hf_weighted_docs(cfg: dict[str, Any], seed: int, prefetch_dir: Path) -> Iterator[str]:
    from huggingface_hub import HfApi, HfFileSystem

    token = os.environ.get("HF_TOKEN")
    token = token.strip() if token and token.strip() else None
    api = HfApi(token=token)
    hfs = HfFileSystem(token=token)
    sources = list(cfg.get("sources") or [])
    if not sources:
        raise ValueError("Config must declare non-empty sources")

    prefetch_dir.mkdir(parents=True, exist_ok=True)
    prefetcher = SingleFilePrefetcher(prefetch_dir, token)

    def source_doc_gen(src: dict[str, Any]) -> Iterator[str]:
        name = str(src["name"])
        filters = src.get("filters") or {}
        norm_cfg = {
            "source": {
                "repo_id": src.get("repo_id", ""),
                "config": src.get("config"),
                "split": src.get("split", "train"),
            },
            "columns": src.get("columns") or {},
        }
        _, files = discover_source_files(
            api, src, global_reverse=bool(cfg.get("reverse_files", False)),
            worker_id=0, num_workers=1, token=token,
        )
        _log(
            f"[source:{name}] discovered {len(files)} file(s) "
            f"(weight={float(src.get('weight', 0.0)):.2f})"
        )
        reader = DomainBatchReader(
            src,
            files,
            {"file_idx": 0, "row_group": 0, "row_offset": 0, "exhausted": False},
            512,
            prefetcher,
            hfs,
            token,
        )
        while not reader.exhausted:
            nxt = reader.next_batch()
            if nxt is None:
                break
            rows, _ = nxt
            for raw in rows:
                norm = normalize_row(raw, norm_cfg, name)
                ok, _ = accepts(norm, filters)
                if ok and norm["text"].strip():
                    yield norm["text"]

    try:
        iters: dict[str, Iterator[str]] = {str(s["name"]): source_doc_gen(s) for s in sources}
        bytes_by_domain: dict[str, int] = {str(s["name"]): 0 for s in sources}
        exhausted: set[str] = set()

        while len(exhausted) < len(sources):
            try:
                domain = choose_deficit_domain(sources, bytes_by_domain, exhausted, seed)
            except StopIteration:
                break
            if domain is None:
                break
            domain_key = domain["name"] if isinstance(domain, dict) else domain
            try:
                doc = next(iters[domain_key])
            except StopIteration:
                exhausted.add(domain_key)
                iters.pop(domain_key, None)
                _log(
                    f"[source:{domain_key}] exhausted after "
                    f"{bytes_by_domain[domain_key] / (1024 * 1024):.1f} MiB"
                )
                continue
            bytes_by_domain[domain_key] += len(doc.encode("utf-8"))
            yield doc
    finally:
        prefetcher.close()


def _iter_unique_docs(raw_iter: Iterator[str], seen_hashes: set[bytes]) -> Iterator[str]:
    for raw in raw_iter:
        norm = raw.rstrip("\n") + "\n"
        if not norm.strip():
            continue
        digest = _doc_digest(norm)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        yield norm


def _pack_token_lists_to_u16_file(
    token_lists: list[list[int]],
    out_path: Path,
    *,
    vocab_size: int,
    eos_token_id: int,
    max_doc_tokens: int | None,
    hard_doc_limit: int | None,
) -> tuple[int, int, int, int, str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.unlink(missing_ok=True)

    flat: list[int] = []
    for ids in token_lists:
        if not ids:
            continue
        if hard_doc_limit is not None and len(ids) > hard_doc_limit:
            ids = ids[:hard_doc_limit]
        if max_doc_tokens is not None and max_doc_tokens > 0:
            for start in range(0, len(ids), max_doc_tokens):
                chunk = ids[start : start + max_doc_tokens]
                if not chunk:
                    continue
                flat.extend(chunk)
                flat.append(eos_token_id)
        else:
            flat.extend(ids)
            flat.append(eos_token_id)

    if not flat:
        raise ValueError(f"Refusing to write empty token shard to {out_path}")

    arr = np.asarray(flat, dtype=np.int64)
    token_id_min = int(arr.min())
    token_id_max = int(arr.max())
    if token_id_min < 0 or token_id_max >= vocab_size:
        raise ValueError(
            f"Token IDs out of bounds [0, {vocab_size}): min={token_id_min}, max={token_id_max}"
        )
    u16 = arr.astype("<u2", copy=False)
    raw = u16.tobytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    with tmp_path.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, out_path)
    file_size = out_path.stat().st_size
    if file_size != len(u16) * 2:
        raise RuntimeError(f"Shard byte mismatch: {file_size} != {len(u16) * 2}")
    return int(u16.size), token_id_min, token_id_max, file_size, sha256


def _write_paired_training_shard(
    *,
    docs: list[str],
    shard_idx: int,
    seed: int,
    out_dir: Path,
    tok_8k: laugh_tok.LaughTokenizer,
    tok_49k: Any,
    vocab_8k: int,
    vocab_49k: int,
    eos_8k: int,
    eos_49k: int,
    prefix_8k: str,
    prefix_49k: str,
    max_doc_tokens: int,
    hard_doc_limit: int,
) -> tuple[int, int]:
    rng = np.random.default_rng(seed + shard_idx)
    perm = rng.permutation(len(docs))
    shuffled_docs = [docs[int(i)] for i in perm]

    # Encode exact same shuffled documents with laugh-tok-8k
    ids_8k = tok_8k.encode_batch(shuffled_docs, add_bos=False, add_eos=False)
    name_8k = f"shard_{shard_idx:05d}.bin"
    path_8k = out_dir / prefix_8k / name_8k
    cnt_8k, min_8k, max_8k, size_8k, sha_8k = _pack_token_lists_to_u16_file(
        ids_8k,
        path_8k,
        vocab_size=vocab_8k,
        eos_token_id=eos_8k,
        max_doc_tokens=max_doc_tokens,
        hard_doc_limit=hard_doc_limit,
    )
    man_8k = build_explicit_v1_manifest(
        shard_id=f"{prefix_8k}_shard_{shard_idx:05d}",
        data_path=name_8k,
        token_count=cnt_8k,
        token_id_min=min_8k,
        token_id_max=max_8k,
        vocab_size=vocab_8k,
        file_size_bytes=size_8k,
        sha256=sha_8k,
    )
    atomic_write_json(out_dir / prefix_8k / f"shard_{shard_idx:05d}.manifest.json", man_8k)

    # Encode exact same shuffled documents with SmolLM2-49k
    ids_49k = tok_49k(
        shuffled_docs,
        add_special_tokens=False,
        truncation=True,
        max_length=hard_doc_limit,
    )["input_ids"]
    name_49k = f"shard_{shard_idx:05d}.bin"
    path_49k = out_dir / prefix_49k / name_49k
    cnt_49k, min_49k, max_49k, size_49k, sha_49k = _pack_token_lists_to_u16_file(
        ids_49k,
        path_49k,
        vocab_size=vocab_49k,
        eos_token_id=eos_49k,
        max_doc_tokens=max_doc_tokens,
        hard_doc_limit=hard_doc_limit,
    )
    man_49k = build_explicit_v1_manifest(
        shard_id=f"{prefix_49k}_shard_{shard_idx:05d}",
        data_path=name_49k,
        token_count=cnt_49k,
        token_id_min=min_49k,
        token_id_max=max_49k,
        vocab_size=vocab_49k,
        file_size_bytes=size_49k,
        sha256=sha_49k,
    )
    atomic_write_json(out_dir / prefix_49k / f"shard_{shard_idx:05d}.manifest.json", man_49k)
    return cnt_8k, cnt_49k


def run_ablation_pack(
    *,
    config_path: Path,
    output_dir: Path,
    local_corpus: Path | None = None,
    tokenizer_dir: Path | None = None,
    smollm2_tokenizer_override: str | None = None,
    tokenizer_train_bytes: int | None = None,
    eval_bytes: int | None = None,
    train_target_tokens: int | None = None,
    shard_size_tokens: int | None = None,
    upload_repo_id: str | None = None,
    upload_private: bool = False,
    log_interval_seconds: float = 10.0,
) -> dict[str, Any]:
    _configure_runtime_logging()
    from transformers import AutoTokenizer

    _configure_runtime_logging()
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 4242))

    tok_train_cfg = dict(cfg.get("tokenizer_train") or {})
    eval_cfg = dict(cfg.get("eval") or {})
    train_cfg = dict(cfg.get("train") or {})
    toks_cfg = dict(train_cfg.get("tokenizers") or {})
    tok8_cfg = dict(toks_cfg.get("laugh_tok_8k") or {})
    tok49_cfg = dict(toks_cfg.get("smollm2_49k") or {})

    vocab_8k = int(tok8_cfg.get("vocab_size", tok_train_cfg.get("vocab_size", 8192)))
    min_freq = int(tok_train_cfg.get("min_frequency", 2))
    target_tok_bytes = int(
        tokenizer_train_bytes
        if tokenizer_train_bytes is not None
        else tok_train_cfg.get("target_bytes", 256 * 1024 * 1024)
    )
    target_eval_bytes = int(
        eval_bytes if eval_bytes is not None else eval_cfg.get("target_bytes", 10 * 1024 * 1024)
    )
    target_train_tokens = int(
        train_target_tokens
        if train_target_tokens is not None
        else train_cfg.get("target_tokens_8k", 500_000_000)
    )
    shard_tokens = int(
        shard_size_tokens
        if shard_size_tokens is not None
        else train_cfg.get("shard_size_tokens", 500_000_000)
    )
    max_doc_tokens = int(train_cfg.get("max_doc_tokens", 8192))
    hard_doc_limit = int(train_cfg.get("hard_doc_limit", 65536))

    prefix_8k = str(tok8_cfg.get("path_prefix", "stage1_8k")).strip("/")
    prefix_49k = str(tok49_cfg.get("path_prefix", "stage1_49k")).strip("/")
    eos_8k = int(tok8_cfg.get("eos_token_id", 0))
    vocab_49k = int(tok49_cfg.get("vocab_size", 49152))
    eos_49k = int(tok49_cfg.get("eos_token_id", 0))
    smollm2_id = smollm2_tokenizer_override or str(
        tok49_cfg.get("id", "HuggingFaceTB/SmolLM2-135M")
    )

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tok_out_dir = output_dir / "tokenizer"
    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    run_start = time.monotonic()
    heartbeat_interval = max(0.0, float(log_interval_seconds))
    _log(
        f"[ablation] config={config_path} | output={output_dir} | "
        f"tok_train={target_tok_bytes / (1024 * 1024):.1f} MiB | "
        f"eval={target_eval_bytes / (1024 * 1024):.1f} MiB | "
        f"train_target_8k={target_train_tokens:,} tok | shard_size={shard_tokens:,} tok"
    )

    seen_hashes: set[bytes] = set()
    raw_iter = (
        _iter_local_corpus(local_corpus.expanduser().resolve())
        if local_corpus is not None
        else _iter_hf_weighted_docs(cfg, seed, output_dir / "_prefetch")
    )
    doc_stream = _iter_unique_docs(raw_iter, seen_hashes)

    # 1. Train (or load) custom Rust laugh-tok-8k tokenizer
    if tokenizer_dir is not None:
        _log(f"[tokenizer] Loading existing laugh-tok-8k from {tokenizer_dir}")
        tok_8k = laugh_tok.LaughTokenizer.from_hf_tokenizer(str(tokenizer_dir))
        tok_8k.save_hf_tokenizer(str(tok_out_dir))
    else:
        corpus_tmp = output_dir / "_tokenizer_train_corpus.txt"
        written_bytes = 0
        tok_docs = 0
        t_collect = time.monotonic()
        last_tok_log = t_collect
        _log(
            f"[tokenizer] Collecting ~{target_tok_bytes / (1024 * 1024):.1f} MiB "
            f"of unique text for laugh-tok-{vocab_8k}..."
        )
        with corpus_tmp.open("w", encoding="utf-8") as fh:
            for doc in doc_stream:
                fh.write(doc)
                written_bytes += len(doc.encode("utf-8"))
                tok_docs += 1
                now = time.monotonic()
                if now - last_tok_log >= heartbeat_interval:
                    elapsed = max(1e-6, now - t_collect)
                    pct = min(100.0, 100.0 * written_bytes / max(1, target_tok_bytes))
                    _log(
                        f"[tokenizer] corpus {written_bytes / (1024 * 1024):.1f}/"
                        f"{target_tok_bytes / (1024 * 1024):.1f} MiB ({pct:.1f}%) | "
                        f"docs={tok_docs:,} | {(written_bytes / (1024 * 1024)) / elapsed:.1f} MiB/s"
                    )
                    last_tok_log = now
                if written_bytes >= target_tok_bytes:
                    break
        if written_bytes == 0:
            raise RuntimeError("No documents available to train laugh-tok-8k")
        t_train = time.monotonic()
        _log(
            f"[tokenizer] Training Rust BPE (vocab_size={vocab_8k}, min_freq={min_freq}) "
            f"on {written_bytes / (1024 * 1024):.1f} MiB ({tok_docs:,} docs)..."
        )
        tok_8k = laugh_tok.train_from_files(
            [str(corpus_tmp)], vocab_size=vocab_8k, min_frequency=min_freq
        )
        tok_8k.save_hf_tokenizer(str(tok_out_dir))
        corpus_tmp.unlink(missing_ok=True)
        _log(
            f"[tokenizer] Ready vocab_size={tok_8k.vocab_size} | "
            f"cached_pretokens={tok_8k.cached_pretokens:,} | "
            f"train_elapsed={time.monotonic() - t_train:.2f}s -> {tok_out_dir}"
        )

    effective_vocab_8k = int(tok_8k.vocab_size)
    if eos_8k != int(tok_8k.eos_token_id):
        raise ValueError(f"Expected eos_token_id={eos_8k}, got {tok_8k.eos_token_id}")

    # Load baseline 49k tokenizer
    tok_49k = AutoTokenizer.from_pretrained(
        smollm2_id,
        use_fast=True,
        model_max_length=10_000_000,
    )
    if tok_49k.eos_token_id is not None and int(tok_49k.eos_token_id) != eos_49k:
        raise ValueError(
            f"SmolLM2 eos_token_id={tok_49k.eos_token_id} != expected {eos_49k}"
        )

    # 2. Materialize disjoint heldout_val.txt and pack both eval shards (zero drops)
    eval_docs: list[str] = []
    eval_bytes_acc = 0
    eval_txt_name = str(eval_cfg.get("text_file", "heldout_val.txt"))
    eval_txt_path = eval_dir / eval_txt_name
    t_eval = time.monotonic()
    last_eval_log = t_eval
    with eval_txt_path.open("w", encoding="utf-8") as fh:
        for doc in doc_stream:
            fh.write(doc)
            eval_docs.append(doc)
            eval_bytes_acc += len(doc.encode("utf-8"))
            now = time.monotonic()
            if now - last_eval_log >= heartbeat_interval:
                pct = min(100.0, 100.0 * eval_bytes_acc / max(1, target_eval_bytes))
                _log(
                    f"[eval] collecting {eval_bytes_acc / (1024 * 1024):.2f}/"
                    f"{target_eval_bytes / (1024 * 1024):.2f} MiB ({pct:.1f}%) | "
                    f"docs={len(eval_docs):,}"
                )
                last_eval_log = now
            if eval_bytes_acc >= target_eval_bytes:
                break
    if not eval_docs:
        raise RuntimeError("No documents available for disjoint eval slice")

    utf8_bytes = int(eval_txt_path.stat().st_size)
    if utf8_bytes != eval_bytes_acc:
        raise RuntimeError(
            f"heldout_val.txt byte count mismatch: {utf8_bytes} != {eval_bytes_acc}"
        )

    eval_raw_8k = tok_8k.encode_to_u16_bytes(eval_docs, add_bos=False, add_eos=True)
    eval_arr_8k = np.frombuffer(eval_raw_8k, dtype="<u2")
    if eval_arr_8k.size == 0 or int(eval_arr_8k.max()) >= effective_vocab_8k:
        raise ValueError("Invalid 8k eval token IDs")
    eval_8k_path = eval_dir / "heldout_val_8k.bin"
    eval_8k_path.write_bytes(eval_raw_8k)
    eval_tokens_8k = int(eval_arr_8k.size)

    eval_ids_49k = tok_49k(
        eval_docs,
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    eval_49k_path = eval_dir / "heldout_val_49k.bin"
    eval_tokens_49k, _, _, _, _ = _pack_token_lists_to_u16_file(
        eval_ids_49k,
        eval_49k_path,
        vocab_size=vocab_49k,
        eos_token_id=eos_49k,
        max_doc_tokens=None,
        hard_doc_limit=None,
    )

    eval_manifest = {
        "text_file": eval_txt_name,
        "utf8_bytes": utf8_bytes,
        "shards": {
            str(tok8_cfg.get("name", "laugh-tok-8k")): {
                "file": eval_8k_path.name,
                "token_count": eval_tokens_8k,
                "vocab_size": effective_vocab_8k,
                "eos_token_id": eos_8k,
            },
            str(tok49_cfg.get("name", "smollm2-49k")): {
                "file": eval_49k_path.name,
                "token_count": eval_tokens_49k,
                "vocab_size": vocab_49k,
                "eos_token_id": eos_49k,
            },
        },
    }
    atomic_write_json(eval_dir / "eval_manifest.json", eval_manifest)
    _log(
        f"[eval] utf8_bytes={utf8_bytes:,} ({len(eval_docs):,} docs) | "
        f"8k={eval_tokens_8k:,} tok ({eval_tokens_8k / max(1, utf8_bytes):.3f} tok/B) | "
        f"49k={eval_tokens_49k:,} tok ({eval_tokens_49k / max(1, utf8_bytes):.3f} tok/B)"
    )

    # 3. Collect training documents & pack exact same shuffled docs for both tokenizers
    docs_buf: list[str] = []
    shard_tokens_8k_acc = 0
    est_total_tokens_8k = 0
    true_total_tokens_8k = 0
    true_total_tokens_49k = 0
    train_docs_seen = 0
    shard_idx = 0

    t_pack = time.monotonic()
    last_train_log = t_pack

    def _maybe_log_heartbeat(*, force: bool = False) -> None:
        nonlocal last_train_log
        now = time.monotonic()
        if not force and (now - last_train_log < heartbeat_interval):
            return
        elapsed = max(1e-6, now - t_pack)
        pct = min(100.0, 100.0 * est_total_tokens_8k / max(1, target_train_tokens))
        rate_ktok = (est_total_tokens_8k / 1000.0) / elapsed
        eta = _format_eta(elapsed, est_total_tokens_8k, target_train_tokens)
        _log(
            f"[train] {est_total_tokens_8k:,}/{target_train_tokens:,} 8k-tok ({pct:.1f}%) | "
            f"shards={shard_idx} | docs={train_docs_seen:,} | "
            f"{rate_ktok:.1f} ktok/s | eta={eta}"
        )
        last_train_log = now

    def _flush_shard() -> None:
        nonlocal shard_idx, true_total_tokens_8k, true_total_tokens_49k, shard_tokens_8k_acc
        t_flush = time.monotonic()
        n_docs = len(docs_buf)
        c8, c49 = _write_paired_training_shard(
            docs=docs_buf,
            shard_idx=shard_idx,
            seed=seed,
            out_dir=output_dir,
            tok_8k=tok_8k,
            tok_49k=tok_49k,
            vocab_8k=effective_vocab_8k,
            vocab_49k=vocab_49k,
            eos_8k=eos_8k,
            eos_49k=eos_49k,
            prefix_8k=prefix_8k,
            prefix_49k=prefix_49k,
            max_doc_tokens=max_doc_tokens,
            hard_doc_limit=hard_doc_limit,
        )
        true_total_tokens_8k += c8
        true_total_tokens_49k += c49
        _log(
            f"[shard {shard_idx:05d}] docs={n_docs:,} | "
            f"{prefix_8k}={c8:,} tok ({(c8 * 2) / (1024 * 1024):.1f} MiB) | "
            f"{prefix_49k}={c49:,} tok ({(c49 * 2) / (1024 * 1024):.1f} MiB) | "
            f"flush={time.monotonic() - t_flush:.2f}s"
        )
        shard_idx += 1
        docs_buf.clear()
        shard_tokens_8k_acc = 0

    batch_docs: list[str] = []
    for doc in doc_stream:
        batch_docs.append(doc)
        if len(batch_docs) < 256:
            continue
        encoded_lens = tok_8k.encode_batch(batch_docs, add_bos=False, add_eos=False)
        for d, ids in zip(batch_docs, encoded_lens):
            est_toks = min(len(ids), hard_doc_limit) + 1
            docs_buf.append(d)
            train_docs_seen += 1
            shard_tokens_8k_acc += est_toks
            est_total_tokens_8k += est_toks
            if shard_tokens_8k_acc >= shard_tokens or est_total_tokens_8k >= target_train_tokens:
                _flush_shard()
                if est_total_tokens_8k >= target_train_tokens:
                    break
        batch_docs.clear()
        _maybe_log_heartbeat()
        if est_total_tokens_8k >= target_train_tokens:
            break

    if batch_docs and est_total_tokens_8k < target_train_tokens:
        encoded_lens = tok_8k.encode_batch(batch_docs, add_bos=False, add_eos=False)
        for d, ids in zip(batch_docs, encoded_lens):
            est_toks = min(len(ids), hard_doc_limit) + 1
            docs_buf.append(d)
            train_docs_seen += 1
            shard_tokens_8k_acc += est_toks
            est_total_tokens_8k += est_toks
            if shard_tokens_8k_acc >= shard_tokens or est_total_tokens_8k >= target_train_tokens:
                _flush_shard()
                if est_total_tokens_8k >= target_train_tokens:
                    break

    if docs_buf:
        _flush_shard()

    if shard_idx == 0:
        raise RuntimeError("No training shards written; corpus exhausted during tokenizer/eval slices")

    _maybe_log_heartbeat(force=True)
    _log(
        f"[ablation] Completed {shard_idx} paired shard(s) in {time.monotonic() - run_start:.2f}s | "
        f"8k={true_total_tokens_8k:,} tok | 49k={true_total_tokens_49k:,} tok"
    )

    if upload_repo_id:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required when --upload-repo-id is specified")
        _log(f"[upload] Uploading {output_dir} -> dataset:{upload_repo_id} (private={upload_private})")
        api = HfApi(token=token.strip())
        api.create_repo(
            repo_id=upload_repo_id,
            repo_type="dataset",
            private=upload_private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(output_dir),
            repo_id=upload_repo_id,
            repo_type="dataset",
            commit_message="Add paired laugh-tok-8k vs smollm2-49k ablation shards and eval manifest",
        )
        _log(f"[upload] Finished upload to https://huggingface.co/datasets/{upload_repo_id}")

    return {
        "output_dir": str(output_dir),
        "vocab_size_8k": effective_vocab_8k,
        "shards_written": shard_idx,
        "train_tokens_8k": true_total_tokens_8k,
        "train_tokens_49k": true_total_tokens_49k,
        "eval_manifest": eval_manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train laugh-tok-8k and pack paired 8k vs 49k reasoning ablation shards."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-corpus", type=Path, default=None)
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--smollm2-tokenizer", default=None)
    parser.add_argument("--tokenizer-train-bytes", type=int, default=None)
    parser.add_argument("--eval-bytes", type=int, default=None)
    parser.add_argument("--train-target-tokens", type=int, default=None)
    parser.add_argument("--shard-size-tokens", type=int, default=None)
    parser.add_argument("--log-interval-seconds", type=float, default=10.0)
    parser.add_argument("--upload-repo-id", default=None)
    parser.add_argument("--upload-private", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_runtime_logging()
    args = parse_args(argv)
    summary = run_ablation_pack(
        config_path=args.config,
        output_dir=args.output_dir,
        local_corpus=args.local_corpus,
        tokenizer_dir=args.tokenizer_dir,
        smollm2_tokenizer_override=args.smollm2_tokenizer,
        tokenizer_train_bytes=args.tokenizer_train_bytes,
        eval_bytes=args.eval_bytes,
        train_target_tokens=args.train_target_tokens,
        shard_size_tokens=args.shard_size_tokens,
        upload_repo_id=args.upload_repo_id,
        upload_private=args.upload_private,
        log_interval_seconds=args.log_interval_seconds,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
