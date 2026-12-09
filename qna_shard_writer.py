#!/usr/bin/env python3
"""Streaming TrainLM-compatible uint32/uint16 + TokenSidecar shard writer & HF Xet uploader."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import zstandard as zstd

_SHARD_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,96}\Z")
_UINT32_LIMIT = 1 << 32
_UINT16_LIMIT = 1 << 16


@dataclass(frozen=True, slots=True)
class PackedShardSummary:
    stage: str
    output_dir: Path
    manifest_paths: tuple[Path, ...]
    total_tokens: int
    total_documents: int
    has_sidecars: bool
    next_shard_index: int = 0


def enable_hf_xet() -> None:
    """Configure Hugging Face Xet high-performance transfers (replacing deprecated hf_transfer)."""
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def _to_int64_array(values: Iterable[int], *, label: str) -> np.ndarray:
    if isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"{label} must be ints.")
        return values.astype(np.int64, copy=False).ravel()
    seq = list(values)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in seq):
        raise TypeError(f"{label} must be ints.")
    return np.asarray(seq, dtype=np.int64)


def _flush_chunk(stream: Any, arrays: list[np.ndarray], *, dtype: np.dtype[Any], digest: Any) -> None:
    if not arrays:
        return
    combined = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
    payload = np.ascontiguousarray(combined, dtype=dtype).tobytes()
    stream.write(payload)
    digest.update(payload)
    arrays.clear()


def write_packed_binary_shard(
    token_documents: Iterable[Iterable[int]],
    output_dir: str | Path,
    *,
    shard_id: str,
    vocab_size: int,
    token_dtype: str = "uint32",
    flush_tokens: int = 65_536,
    target_id_documents: Iterable[Iterable[int]] | None = None,
    loss_mask_documents: Iterable[Iterable[int]] | None = None,
) -> Path:
    """Write documents as one explicit_v1 shard (.bin + .documents.u64 + optional TokenSidecars + .manifest.json)."""
    if not isinstance(shard_id, str) or not _SHARD_ID_RE.fullmatch(shard_id):
        raise ValueError("shard_id must contain only letters, digits, '.', '_' or '-'.")
    if token_dtype not in {"uint32", "uint16"}:
        raise ValueError(f"Unsupported token_dtype {token_dtype!r}; expected 'uint32' or 'uint16'.")
    max_vocab = _UINT32_LIMIT if token_dtype == "uint32" else _UINT16_LIMIT
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or not 1 <= vocab_size <= max_vocab:
        raise ValueError(f"vocab_size must be an integer in [1, {max_vocab}] for {token_dtype}.")
    if isinstance(flush_tokens, bool) or not isinstance(flush_tokens, int) or flush_tokens < 1:
        raise ValueError("flush_tokens must be a positive integer.")

    np_token_dtype = np.dtype("<u4" if token_dtype == "uint32" else "<u2")
    np_u64_dtype = np.dtype("<u8")
    np_i64_dtype = np.dtype("<i8")
    np_u8_dtype = np.dtype(np.uint8)
    item_bytes = np_token_dtype.itemsize

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / f"{shard_id}.bin"
    offsets_path = root / f"{shard_id}.documents.u64"
    target_ids_path = root / f"{shard_id}.target_ids.i64"
    loss_mask_path = root / f"{shard_id}.loss_mask.u8"
    manifest_path = root / f"{shard_id}.manifest.json"
    tmp_paths: list[Path] = []

    def _tmp(suffix: str) -> tuple[int, Path]:
        fd, name = tempfile.mkstemp(prefix=f".{shard_id}.", suffix=suffix, dir=root)
        p = Path(name)
        tmp_paths.append(p)
        return fd, p

    try:
        data_fd, tmp_data = _tmp(".bin.tmp")
        off_fd, tmp_off = _tmp(".u64.tmp")
        token_digest = hashlib.sha256()
        offsets_digest = hashlib.sha256()
        token_chunks: list[np.ndarray] = []
        token_buf_len = 0
        doc_lengths: list[int] = []

        tgt_fd: int | None = None
        tmp_tgt: Path | None = None
        tgt_digest = hashlib.sha256() if target_id_documents is not None else None
        tgt_chunks: list[np.ndarray] = []
        tgt_buf_len = 0
        if target_id_documents is not None:
            tgt_fd, tmp_tgt = _tmp(".target_ids.i64.tmp")

        mask_fd: int | None = None
        tmp_mask: Path | None = None
        mask_digest = hashlib.sha256() if loss_mask_documents is not None else None
        mask_chunks: list[np.ndarray] = []
        mask_buf_len = 0
        if loss_mask_documents is not None:
            mask_fd, tmp_mask = _tmp(".loss_mask.u8.tmp")

        token_count = 0
        document_count = 0
        token_min: int | None = None
        token_max: int | None = None
        target_iter = iter(target_id_documents) if target_id_documents is not None else None
        mask_iter = iter(loss_mask_documents) if loss_mask_documents is not None else None

        with (
            os.fdopen(data_fd, "wb") as data_stream,
            os.fdopen(off_fd, "wb") as off_stream,
        ):
            tgt_stream = os.fdopen(tgt_fd, "wb") if tgt_fd is not None else None
            mask_stream = os.fdopen(mask_fd, "wb") if mask_fd is not None else None
            try:
                for doc in token_documents:
                    if isinstance(doc, (str, bytes, bytearray)):
                        raise TypeError("Each document must be an iterable of int token IDs.")
                    arr = _to_int64_array(doc, label="Token IDs")
                    doc_len = int(arr.size)
                    if doc_len > 0:
                        arr_min = int(arr.min())
                        arr_max = int(arr.max())
                        if arr_min < 0 or arr_max >= vocab_size:
                            raise ValueError(
                                f"Token ID outside [0, {vocab_size}): min={arr_min}, max={arr_max}."
                            )
                        token_min = arr_min if token_min is None else min(token_min, arr_min)
                        token_max = arr_max if token_max is None else max(token_max, arr_max)
                        token_chunks.append(arr)
                        token_buf_len += doc_len
                        token_count += doc_len
                        document_count += 1
                        doc_lengths.append(doc_len)
                        if token_buf_len >= flush_tokens:
                            _flush_chunk(
                                data_stream, token_chunks, dtype=np_token_dtype, digest=token_digest
                            )
                            token_buf_len = 0

                    if target_iter is not None:
                        assert tgt_stream is not None and tgt_digest is not None
                        t_arr = _to_int64_array(next(target_iter), label="target_ids")
                        if int(t_arr.size) != doc_len:
                            raise ValueError("target_ids document length mismatch.")
                        if doc_len > 0:
                            invalid_t = (t_arr != -100) & ((t_arr < 0) | (t_arr >= vocab_size))
                            if bool(invalid_t.any()):
                                raise ValueError(f"target_ids contain value outside [-100, {vocab_size}).")
                            tgt_chunks.append(t_arr)
                            tgt_buf_len += doc_len
                            if tgt_buf_len >= flush_tokens:
                                _flush_chunk(
                                    tgt_stream, tgt_chunks, dtype=np_i64_dtype, digest=tgt_digest
                                )
                                tgt_buf_len = 0

                    if mask_iter is not None:
                        assert mask_stream is not None and mask_digest is not None
                        m_arr = _to_int64_array(next(mask_iter), label="loss_mask")
                        if int(m_arr.size) != doc_len:
                            raise ValueError("loss_mask document length mismatch.")
                        if doc_len > 0:
                            if bool(((m_arr != 0) & (m_arr != 1)).any()):
                                raise ValueError("loss_mask values must be 0/1.")
                            mask_chunks.append(m_arr)
                            mask_buf_len += doc_len
                            if mask_buf_len >= flush_tokens:
                                _flush_chunk(
                                    mask_stream, mask_chunks, dtype=np_u8_dtype, digest=mask_digest
                                )
                                mask_buf_len = 0

                _flush_chunk(data_stream, token_chunks, dtype=np_token_dtype, digest=token_digest)
                offsets = np.empty(len(doc_lengths) + 1, dtype=np_u64_dtype)
                offsets[0] = 0
                if doc_lengths:
                    np.cumsum(np.asarray(doc_lengths, dtype=np_u64_dtype), out=offsets[1:])
                off_payload = offsets.tobytes()
                off_stream.write(off_payload)
                offsets_digest.update(off_payload)

                data_stream.flush()
                off_stream.flush()
                if tgt_stream is not None and tgt_digest is not None:
                    _flush_chunk(tgt_stream, tgt_chunks, dtype=np_i64_dtype, digest=tgt_digest)
                    tgt_stream.flush()
                if mask_stream is not None and mask_digest is not None:
                    _flush_chunk(mask_stream, mask_chunks, dtype=np_u8_dtype, digest=mask_digest)
                    mask_stream.flush()
            finally:
                if tgt_stream is not None:
                    tgt_stream.close()
                if mask_stream is not None:
                    mask_stream.close()

        if token_count == 0 or document_count == 0 or token_min is None or token_max is None:
            raise ValueError("At least one non-empty token document is required.")

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "manifest_type": "packed_binary_shard",
            "shard_id": shard_id,
            "data_path": data_path.name,
            "compatibility_profile": "explicit_v1",
            "header_bytes": 0,
            "token_dtype": token_dtype,
            "byte_order": "little",
            "token_count": token_count,
            "token_id_min": token_min,
            "token_id_max": token_max,
            "vocab_size": vocab_size,
            "file_size_bytes": token_count * item_bytes,
            "sha256": token_digest.hexdigest(),
            "documents": {
                "storage": "uint64_offsets",
                "document_count": document_count,
                "path": offsets_path.name,
                "sha256": offsets_digest.hexdigest(),
                "size_bytes": (document_count + 1) * 8,
            },
            "target_ids": (
                {
                    "path": target_ids_path.name,
                    "dtype": "int64",
                    "sha256": tgt_digest.hexdigest(),
                    "size_bytes": token_count * 8,
                }
                if tgt_digest is not None
                else None
            ),
            "loss_mask": (
                {
                    "path": loss_mask_path.name,
                    "dtype": "uint8",
                    "sha256": mask_digest.hexdigest(),
                    "size_bytes": token_count,
                }
                if mask_digest is not None
                else None
            ),
        }
        man_fd, tmp_man = _tmp(".manifest.tmp")
        with os.fdopen(man_fd, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        os.replace(tmp_data, data_path)
        os.replace(tmp_off, offsets_path)
        if tmp_tgt is not None:
            os.replace(tmp_tgt, target_ids_path)
        if tmp_mask is not None:
            os.replace(tmp_mask, loss_mask_path)
        os.replace(tmp_man, manifest_path)
        tmp_paths.clear()
        return manifest_path
    finally:
        for leftover in tmp_paths:
            if leftover.exists():
                leftover.unlink(missing_ok=True)


def pack_token_documents_to_shards(
    token_documents: Iterable[Sequence[int]],
    output_dir: str | Path,
    *,
    vocab_size: int,
    token_dtype: str = "uint32",
    shard_prefix: str = "shard",
    shard_tokens: int = 50_000_000,
    max_total_tokens: int | None = None,
    target_id_documents: Iterable[Sequence[int]] | None = None,
    loss_mask_documents: Iterable[Sequence[int]] | None = None,
    stage: str = "stage1",
    start_shard_index: int = 0,
    flush_every_shards: int | None = None,
    on_shard_batch: Callable[[list[Path], int, int, int], None] | None = None,
) -> PackedShardSummary:
    """Pack token (and optional TokenSidecar) documents into checksummed explicit_v1 shards."""
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1.")
    if max_total_tokens is not None and max_total_tokens < 1:
        raise ValueError("max_total_tokens must be >= 1 when provided.")
    if start_shard_index < 0:
        raise ValueError("start_shard_index must be >= 0.")
    if flush_every_shards is not None and flush_every_shards < 1:
        raise ValueError("flush_every_shards must be >= 1.")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    target_iter = iter(target_id_documents) if target_id_documents is not None else None
    mask_iter = iter(loss_mask_documents) if loss_mask_documents is not None else None

    shard_docs: list[list[int]] = []
    shard_targets: list[list[int]] = []
    shard_masks: list[list[int]] = []
    shard_token_count = 0
    shard_index = int(start_shard_index)
    total_tokens = 0
    total_documents = 0
    manifests: list[Path] = []
    pending_batch: list[Path] = []

    def _emit_batch() -> None:
        if on_shard_batch is not None and pending_batch:
            on_shard_batch(list(pending_batch), shard_index, total_tokens, total_documents)
        pending_batch.clear()

    def _flush() -> None:
        nonlocal shard_index, shard_token_count
        if not shard_docs:
            return
        mpath = write_packed_binary_shard(
            shard_docs,
            root,
            shard_id=f"{shard_prefix}_{shard_index:05d}",
            vocab_size=vocab_size,
            token_dtype=token_dtype,
            target_id_documents=shard_targets if target_iter is not None else None,
            loss_mask_documents=shard_masks if mask_iter is not None else None,
        )
        manifests.append(mpath)
        pending_batch.append(mpath)
        shard_docs.clear()
        shard_targets.clear()
        shard_masks.clear()
        shard_token_count = 0
        shard_index += 1
        if flush_every_shards is not None and len(pending_batch) >= flush_every_shards:
            _emit_batch()

    for doc in token_documents:
        doc_ids = doc if isinstance(doc, (list, np.ndarray)) else list(doc)
        tgt_doc = (
            (lambda x: x if isinstance(x, (list, np.ndarray)) else list(x))(next(target_iter))
            if target_iter is not None
            else None
        )
        msk_doc = (
            (lambda x: x if isinstance(x, (list, np.ndarray)) else list(x))(next(mask_iter))
            if mask_iter is not None
            else None
        )
        if len(doc_ids) == 0:
            continue
        if max_total_tokens is not None and total_tokens >= max_total_tokens:
            break
        if shard_docs and shard_token_count + len(doc_ids) > shard_tokens:
            _flush()
        shard_docs.append(doc_ids)
        if tgt_doc is not None:
            shard_targets.append(tgt_doc)
        if msk_doc is not None:
            shard_masks.append(msk_doc)
        shard_token_count += len(doc_ids)
        total_tokens += len(doc_ids)
        total_documents += 1
        if max_total_tokens is not None and total_tokens >= max_total_tokens:
            break

    _flush()
    _emit_batch()
    if not manifests:
        raise ValueError("No non-empty documents were produced for shard packing.")

    return PackedShardSummary(
        stage=stage,
        output_dir=root,
        manifest_paths=tuple(manifests),
        total_tokens=total_tokens,
        total_documents=total_documents,
        has_sidecars=(target_iter is not None or mask_iter is not None),
        next_shard_index=shard_index,
    )


def load_pack_cursor(cursor_path: str | Path) -> dict[str, int]:
    """Load resumable shard-packing cursor JSON if present."""
    target = Path(cursor_path).expanduser().resolve()
    if not target.is_file():
        return {
            "next_shard_index": 0,
            "total_tokens": 0,
            "total_documents": 0,
            "seen_documents": 0,
            "raw_documents_consumed": 0,
        }
    raw = json.loads(target.read_text(encoding="utf-8"))
    return {
        "next_shard_index": int(raw.get("next_shard_index", 0)),
        "total_tokens": int(raw.get("total_tokens", 0)),
        "total_documents": int(raw.get("total_documents", 0)),
        "seen_documents": int(raw.get("seen_documents", 0)),
        "raw_documents_consumed": int(raw.get("raw_documents_consumed", 0)),
    }


def save_pack_cursor(cursor_path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Atomically persist resumable shard-packing cursor metadata."""
    target = Path(cursor_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def collect_shard_files(manifest_paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for mpath in manifest_paths:
        m = Path(mpath)
        stem = m.name.removesuffix(".manifest.json")
        parent = m.parent
        for cand in (
            m,
            parent / f"{stem}.bin",
            parent / f"{stem}.documents.u64",
            parent / f"{stem}.target_ids.i64",
            parent / f"{stem}.loss_mask.u8",
        ):
            if cand.exists() and cand not in seen:
                seen.add(cand)
                files.append(cand)
    return files


def compress_file_zstd(src: str | Path, dst: str | Path | None = None, *, remove_source: bool = False) -> Path:
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source file for zstd compression missing: {src_path}")
    dst_path = (
        Path(dst).expanduser().resolve()
        if dst is not None
        else src_path.with_name(f"{src_path.name}.zst")
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        try:
            subprocess.run(
                [zstd_bin, "-q", "-f", "-T0", "-o", str(tmp_path), str(src_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError:
            subprocess.run([zstd_bin, "-q", "-f", "-o", str(tmp_path), str(src_path)], check=True)
    else:
        cctx = zstd.ZstdCompressor(level=3)
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            cctx.copy_stream(fin, fout)
    os.replace(tmp_path, dst_path)
    if remove_source and src_path.exists() and src_path != dst_path:
        src_path.unlink()
    return dst_path


def decompress_file_zstd(src: str | Path, dst: str | Path | None = None, *, remove_source: bool = False) -> Path:
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Compressed shard missing: {src_path}")
    if dst is not None:
        dst_path = Path(dst).expanduser().resolve()
    elif src_path.name.endswith(".zst"):
        dst_path = src_path.with_name(src_path.name[:-4])
    else:
        raise ValueError(f"Expected '.zst' suffix for {src_path.name!r}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        subprocess.run([zstd_bin, "-q", "-f", "-d", "-o", str(tmp_path), str(src_path)], check=True)
    else:
        dctx = zstd.ZstdDecompressor()
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            dctx.copy_stream(fin, fout)
    os.replace(tmp_path, dst_path)
    if remove_source and src_path.exists() and src_path != dst_path:
        src_path.unlink()
    return dst_path


def cleanup_hf_cache(extra_dirs: Sequence[str | Path] = (), *, max_cache_bytes: int = 8 * 1024**3) -> None:
    """Prune temporary HF/Xet cache directories so Colab/CloudRift disks stay bounded."""
    candidates: list[Path] = [Path(d).expanduser() for d in extra_dirs]
    for env_key in ("HF_XET_CACHE", "HF_HOME"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val).expanduser())
    for root in candidates:
        if not root.is_dir():
            continue
        files: list[tuple[float, int, Path]] = []
        total = 0
        for p in root.rglob("*"):
            if p.is_file():
                try:
                    st = p.stat()
                    total += st.st_size
                    files.append((st.st_mtime, st.st_size, p))
                except OSError:
                    pass
        if total <= max_cache_bytes:
            continue
        files.sort(key=lambda item: item[0])
        for _mtime, sz, p in files:
            if total <= max_cache_bytes // 2:
                break
            try:
                p.unlink(missing_ok=True)
                total -= sz
            except OSError:
                pass


def _commit_with_backoff(api: Any, *, repo_id: str, operations: list[Any], commit_message: str, token: str | None) -> None:
    for attempt in range(8):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type="dataset",
                operations=operations,
                commit_message=commit_message,
                token=token,
            )
            return
        except Exception as exc:
            msg = str(exc)
            retryable = any(code in msg for code in ("412", "429", "500", "502", "503", "504", "Precondition", "timed out"))
            if not retryable or attempt == 7:
                raise
            delay = min(120.0, float(2**attempt) * random.uniform(0.75, 1.35))
            time.sleep(delay)


def upload_and_prune_shard_batch(
    manifest_paths: Sequence[Path],
    *,
    hf_upload_repo: str | None = None,
    hf_path_prefix: str | None = None,
    hf_token: str | None = None,
    hf_private: bool = True,
    prune_local: bool = True,
    compress: str = "none",
    cursor_path: str | Path | None = None,
    next_shard_index: int = 0,
    total_tokens: int = 0,
    total_documents: int = 0,
    seen_documents: int = 0,
    raw_documents_consumed: int = 0,
    hf_api: Any = None,
    cache_dir: str | Path | None = None,
) -> list[Path]:
    """Upload a flushed batch of shards (optionally zstd-compressed) via hf_xet, prune local files, and save cursor."""
    if compress not in {"none", "zstd"}:
        raise ValueError(f"Unsupported compression {compress!r}; expected 'none' or 'zstd'.")
    if hf_upload_repo:
        enable_hf_xet()

    files = collect_shard_files(manifest_paths)
    upload_files: list[Path] = []
    temp_compressed: list[Path] = []
    try:
        if compress == "zstd" and hf_upload_repo:
            for fpath in files:
                if fpath.suffix == ".json" or fpath.name.endswith(".manifest.json"):
                    upload_files.append(fpath)
                else:
                    zst_path = compress_file_zstd(fpath)
                    temp_compressed.append(zst_path)
                    upload_files.append(zst_path)
        else:
            upload_files = list(files)

        if hf_upload_repo:
            prefix = hf_path_prefix.strip("/") if hf_path_prefix else ""
            if hf_api is None:
                from huggingface_hub import CommitOperationAdd, HfApi

                token = hf_token.strip() if hf_token and hf_token.strip() else (os.environ.get("HF_TOKEN") or None)
                api = HfApi(token=token)
                api.create_repo(
                    repo_id=hf_upload_repo,
                    repo_type="dataset",
                    private=hf_private,
                    exist_ok=True,
                )
                ops = [
                    CommitOperationAdd(
                        path_in_repo=f"{prefix}/{fpath.name}" if prefix else fpath.name,
                        path_or_fileobj=str(fpath),
                    )
                    for fpath in upload_files
                ]
                if ops:
                    _commit_with_backoff(
                        api,
                        repo_id=hf_upload_repo,
                        operations=ops,
                        commit_message=f"Add shard batch ending before index {next_shard_index:05d}",
                        token=token,
                    )
            else:
                for fpath in upload_files:
                    path_in_repo = f"{prefix}/{fpath.name}" if prefix else fpath.name
                    hf_api.upload_file(
                        path_or_fileobj=str(fpath),
                        path_in_repo=path_in_repo,
                        repo_id=hf_upload_repo,
                        repo_type="dataset",
                    )
    finally:
        for zst_path in temp_compressed:
            if zst_path.exists():
                zst_path.unlink(missing_ok=True)

    pruned: list[Path] = []
    if prune_local:
        for fpath in files:
            if fpath.exists():
                fpath.unlink()
                pruned.append(fpath)

    if cache_dir is not None:
        cleanup_hf_cache([cache_dir])

    if cursor_path is not None:
        save_pack_cursor(
            cursor_path,
            {
                "next_shard_index": int(next_shard_index),
                "total_tokens": int(total_tokens),
                "total_documents": int(total_documents),
                "seen_documents": int(seen_documents),
                "raw_documents_consumed": int(raw_documents_consumed),
            },
        )
    return pruned


def pull_and_decompress_shards(
    hf_repo: str,
    output_dir: str | Path,
    *,
    path_prefix: str | None = None,
    hf_token: str | None = None,
    remove_compressed: bool = True,
) -> dict[str, Any]:
    """Download shards from HF Hub via hf_xet and decompress any .zst files."""
    from huggingface_hub import snapshot_download

    enable_hf_xet()
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    staging = out_root / f".hf_staging_{os.getpid()}"
    cache_dir = out_root / ".hf_cache"
    prefix = path_prefix.strip("/") if path_prefix else ""
    allow_patterns = [f"{prefix}/*"] if prefix else None
    token = hf_token.strip() if hf_token and hf_token.strip() else (os.environ.get("HF_TOKEN") or None)

    downloaded_count = 0
    try:
        snapshot_download(
            repo_id=hf_repo,
            repo_type="dataset",
            local_dir=str(staging),
            cache_dir=str(cache_dir),
            allow_patterns=allow_patterns,
            token=token,
        )
        src_root = staging / prefix if prefix else staging
        for item in sorted(src_root.glob("*")):
            if item.is_file():
                shutil.move(str(item), str(out_root / item.name))
                downloaded_count += 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(cache_dir, ignore_errors=True)

    decompressed: list[str] = []
    for zst_path in sorted(out_root.glob("*.zst")):
        raw = decompress_file_zstd(zst_path, remove_source=remove_compressed)
        decompressed.append(str(raw))

    return {
        "output_dir": str(out_root),
        "downloaded_files": downloaded_count,
        "decompressed_files": decompressed,
        "manifest_count": len(list(out_root.glob("*.manifest.json"))),
    }


class AsyncShardBatchUploader:
    """Bounded background uploader thread (queue.Queue(maxsize=1)) for shard batches."""

    def __init__(self, maxsize: int = 1) -> None:
        import queue
        import threading

        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(1, int(maxsize)))
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="qna-async-uploader", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                upload_and_prune_shard_batch(**job)
            except BaseException as exc:
                self._error = exc
                return
            finally:
                self._queue.task_done()

    def _check_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("Background shard upload failed.") from self._error

    def submit(self, **kwargs: Any) -> None:
        if self._closed:
            raise RuntimeError("AsyncShardBatchUploader is already closed.")
        self._check_error()
        while True:
            self._check_error()
            try:
                self._queue.put(kwargs, timeout=0.25)
                return
            except Exception:
                if not self._thread.is_alive():
                    self._check_error()
                    raise RuntimeError("Background shard uploader thread exited unexpectedly.")

    def close(self) -> None:
        if self._closed:
            self._check_error()
            return
        self._closed = True
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join()
        self._check_error()

