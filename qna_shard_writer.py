#!/usr/bin/env python3
"""Streaming TrainLM-compatible uint32/uint16 + TokenSidecar shard writer & HF Xet uploader."""
from __future__ import annotations

from array import array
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
import sys
import tempfile
import time
from typing import Any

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


def _write_little_endian(stream: Any, values: list[int], *, typecode: str, digest: Any) -> None:
    if not values:
        return
    block = array(typecode, values)
    if sys.byteorder != "little" and block.itemsize > 1:
        block.byteswap()
    payload = block.tobytes()
    stream.write(payload)
    digest.update(payload)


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

    token_typecode = "I" if token_dtype == "uint32" else "H"
    item_bytes = 4 if token_dtype == "uint32" else 2
    if array(token_typecode).itemsize != item_bytes or array("Q").itemsize != 8:
        raise RuntimeError("Host platform lacks required fixed-width integer array sizes.")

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
        token_buf: list[int] = []
        offset_buf: list[int] = [0]

        tgt_fd: int | None = None
        tmp_tgt: Path | None = None
        tgt_digest = hashlib.sha256() if target_id_documents is not None else None
        tgt_buf: list[int] = []
        if target_id_documents is not None:
            tgt_fd, tmp_tgt = _tmp(".target_ids.i64.tmp")

        mask_fd: int | None = None
        tmp_mask: Path | None = None
        mask_digest = hashlib.sha256() if loss_mask_documents is not None else None
        mask_buf: list[int] = []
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
                    tgt_doc = list(next(target_iter)) if target_iter is not None else None
                    mask_doc = list(next(mask_iter)) if mask_iter is not None else None

                    doc_len = 0
                    for tok in doc:
                        if isinstance(tok, bool) or not isinstance(tok, int):
                            raise TypeError("Token IDs must be ints.")
                        if not 0 <= tok < vocab_size:
                            raise ValueError(f"Token ID {tok} outside [0, {vocab_size}).")
                        token_buf.append(tok)
                        token_count += 1
                        doc_len += 1
                        token_min = tok if token_min is None else min(token_min, tok)
                        token_max = tok if token_max is None else max(token_max, tok)
                        if len(token_buf) >= flush_tokens:
                            _write_little_endian(
                                data_stream, token_buf, typecode=token_typecode, digest=token_digest
                            )
                            token_buf.clear()

                    if tgt_doc is not None:
                        if len(tgt_doc) != doc_len:
                            raise ValueError("target_ids document length mismatch.")
                        assert tgt_stream is not None and tgt_digest is not None
                        for t_val in tgt_doc:
                            if t_val != -100 and not (0 <= t_val < vocab_size):
                                raise ValueError(f"target_id {t_val} outside [-100, {vocab_size}).")
                            tgt_buf.append(int(t_val))
                            if len(tgt_buf) >= flush_tokens:
                                _write_little_endian(
                                    tgt_stream, tgt_buf, typecode="q", digest=tgt_digest
                                )
                                tgt_buf.clear()

                    if mask_doc is not None:
                        if len(mask_doc) != doc_len:
                            raise ValueError("loss_mask document length mismatch.")
                        assert mask_stream is not None and mask_digest is not None
                        for m_val in mask_doc:
                            if m_val not in (0, 1):
                                raise ValueError(f"loss_mask values must be 0/1, got {m_val}.")
                            mask_buf.append(int(m_val))
                            if len(mask_buf) >= flush_tokens:
                                _write_little_endian(
                                    mask_stream, mask_buf, typecode="B", digest=mask_digest
                                )
                                mask_buf.clear()

                    if doc_len > 0:
                        document_count += 1
                        offset_buf.append(token_count)
                        if len(offset_buf) >= flush_tokens:
                            _write_little_endian(
                                off_stream, offset_buf, typecode="Q", digest=offsets_digest
                            )
                            offset_buf.clear()

                _write_little_endian(
                    data_stream, token_buf, typecode=token_typecode, digest=token_digest
                )
                _write_little_endian(
                    off_stream, offset_buf, typecode="Q", digest=offsets_digest
                )
                data_stream.flush()
                off_stream.flush()
                if tgt_stream is not None and tgt_digest is not None:
                    _write_little_endian(tgt_stream, tgt_buf, typecode="q", digest=tgt_digest)
                    tgt_stream.flush()
                if mask_stream is not None and mask_digest is not None:
                    _write_little_endian(mask_stream, mask_buf, typecode="B", digest=mask_digest)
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
        doc_ids = [int(t) for t in doc]
        tgt_doc = [int(t) for t in next(target_iter)] if target_iter is not None else None
        msk_doc = [int(t) for t in next(mask_iter)] if mask_iter is not None else None
        if not doc_ids:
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
