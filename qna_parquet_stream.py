#!/usr/bin/env python3
"""O(1)-resumable Parquet file & row-group streamer with SingleFilePrefetcher.

Adapted from smol_stream_pack.py for Stage 1 and Stage 2 Q&A preparation so
resuming on any cold VM jumps directly to (file_idx, row_group, row_offset)
without downloading or scanning earlier Parquet files or row groups.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from typing import Any

import pyarrow.parquet as pq

TWO_GIB = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ParquetFileEntry:
    path: str
    size: int
    revision: str = "main"
    local_override: Path | None = None


def _matches_source_filter(
    norm_path: str,
    *,
    config_name: str | None,
    data_dir: str | None,
    split: str,
) -> bool:
    if not norm_path.lower().endswith(".parquet"):
        return False
    parts = [p for p in norm_path.split("/") if p]
    if data_dir:
        dd = data_dir.strip("/")
        if not (norm_path == dd or norm_path.startswith(f"{dd}/")):
            return False
    if config_name and config_name.lower() != "default":
        cfg = config_name.strip("/")
        if cfg not in parts and f"/{cfg}/" not in f"/{norm_path}/":
            return False
    if split and split != "train":
        sp = split.strip("/")
        if sp not in parts and f"{sp}-" not in Path(norm_path).name and f"{sp}_" not in Path(norm_path).name:
            return False
    return True


def discover_source_parquet_files(
    repo_id: str,
    *,
    config_name: str | None = None,
    data_dir: str | None = None,
    split: str = "train",
    token: str | None = None,
    local_files: Sequence[str | Path] | None = None,
    hf_api: Any = None,
) -> tuple[str, list[ParquetFileEntry]]:
    """List and deterministically sort Parquet files for one HF dataset source."""
    if local_files is not None:
        entries = [
            ParquetFileEntry(
                path=Path(p).name,
                size=Path(p).stat().st_size,
                revision="local",
                local_override=Path(p).expanduser().resolve(),
            )
            for p in local_files
        ]
        entries.sort(key=lambda e: e.path)
        return "local", entries

    from huggingface_hub import HfApi

    api = hf_api if hf_api is not None else HfApi(token=token)
    info = api.dataset_info(repo_id=repo_id, token=token)
    revision = str(getattr(info, "sha", None) or "main")

    prefix = data_dir.strip("/") if data_dir else None
    tree_iter = api.list_repo_tree(
        repo_id=repo_id,
        repo_type="dataset",
        path_in_repo=prefix,
        recursive=True,
        revision=revision,
        token=token,
    )
    entries: list[ParquetFileEntry] = []
    seen: set[str] = set()
    for item in tree_iter:
        item_path = getattr(item, "path", None)
        item_size = getattr(item, "size", None)
        if not item_path or item_size is None:
            continue
        norm = str(item_path).strip("/")
        if norm in seen:
            continue
        if _matches_source_filter(norm, config_name=config_name, data_dir=data_dir, split=split):
            seen.add(norm)
            entries.append(ParquetFileEntry(path=norm, size=int(item_size), revision=revision))

    if not entries and (config_name or (split and split != "train")):
        # Fallback: list all parquet files if repo uses non-standard directory layout
        for item in api.list_repo_tree(
            repo_id=repo_id,
            repo_type="dataset",
            path_in_repo=prefix,
            recursive=True,
            revision=revision,
            token=token,
        ):
            item_path = getattr(item, "path", None)
            item_size = getattr(item, "size", None)
            if not item_path or item_size is None:
                continue
            norm = str(item_path).strip("/")
            if norm.lower().endswith(".parquet") and norm not in seen:
                seen.add(norm)
                entries.append(ParquetFileEntry(path=norm, size=int(item_size), revision=revision))

    entries.sort(key=lambda e: e.path)
    return revision, entries


class SingleFilePrefetcher:
    """Background prefetcher keeping at most active + 1 next <=2GiB Parquet file on disk."""

    def __init__(self, prefetch_root: Path, token: str | None) -> None:
        self.prefetch_root = prefetch_root
        self.prefetch_root.mkdir(parents=True, exist_ok=True)
        self.token = token
        self.lock = threading.Lock()
        self.in_flight: dict[tuple[str, int], tuple[threading.Event, dict[str, Any]]] = {}

    def _file_dir(self, domain: str, file_idx: int) -> Path:
        safe = domain.replace("/", "_").replace(":", "_")
        return self.prefetch_root / safe / f"f{file_idx:05d}"

    def _download_one(
        self, domain: str, file_idx: int, repo_id: str, entry: ParquetFileEntry
    ) -> Path:
        if entry.local_override is not None:
            return entry.local_override
        from huggingface_hub import hf_hub_download

        target_dir = self._file_dir(domain, file_idx)
        target_dir.mkdir(parents=True, exist_ok=True)
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=entry.path,
            repo_type="dataset",
            revision=entry.revision,
            token=self.token,
            local_dir=str(target_dir),
        )
        return Path(local_path)

    def submit(
        self, domain: str, repo_id: str, file_idx: int, entry: ParquetFileEntry
    ) -> None:
        if entry.local_override is not None or entry.size > TWO_GIB:
            return
        key = (domain, file_idx)
        with self.lock:
            if key in self.in_flight:
                return
            done = threading.Event()
            box: dict[str, Any] = {}
            self.in_flight[key] = (done, box)

        def _worker() -> None:
            try:
                box["path"] = self._download_one(domain, file_idx, repo_id, entry)
            except BaseException as exc:
                box["error"] = exc
            finally:
                done.set()

        t = threading.Thread(
            target=_worker, name=f"qna-prefetch-{file_idx}", daemon=True
        )
        t.start()

    def get(
        self, domain: str, repo_id: str, file_idx: int, entry: ParquetFileEntry
    ) -> Path:
        if entry.local_override is not None:
            return entry.local_override
        key = (domain, file_idx)
        with self.lock:
            item = self.in_flight.pop(key, None)
        if item is None:
            return self._download_one(domain, file_idx, repo_id, entry)
        done, box = item
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["path"]

    def cleanup_file(self, domain: str, file_idx: int, entry: ParquetFileEntry) -> None:
        if entry.local_override is not None:
            return
        shutil.rmtree(self._file_dir(domain, file_idx), ignore_errors=True)


def _select_read_columns(
    text_columns: Sequence[str],
    available: Sequence[str],
    *,
    format_messages: bool,
) -> list[str]:
    wanted: list[str] = list(text_columns)
    if format_messages:
        wanted.extend(["messages", "turns", "text"])
    wanted.extend(["language", "language_score", "is_generated", "is_vendor"])
    avail_set = set(available)
    selected = list(dict.fromkeys(c for c in wanted if c in avail_set))
    return selected or list(available)


class QnaParquetDomainReader:
    """Sequential O(1)-resumable Parquet reader yielding (rows, row_end_cursors) for one source."""

    def __init__(
        self,
        *,
        source_key: str,
        repo_id: str,
        files: Sequence[ParquetFileEntry],
        text_columns: Sequence[str],
        format_messages: bool = False,
        cursor: Mapping[str, Any] | None = None,
        batch_size: int = 1024,
        prefetcher: SingleFilePrefetcher,
        hfs: Any = None,
    ) -> None:
        self.source_key = source_key
        self.repo_id = repo_id
        self.files = list(files)
        self.text_columns = tuple(text_columns)
        self.format_messages = bool(format_messages)
        self.batch_size = max(1, int(batch_size))
        self.prefetcher = prefetcher
        self.hfs = hfs

        cur = cursor or {}
        self.file_idx = int(cur.get("file_idx", 0))
        self.row_group = int(cur.get("row_group", 0))
        self.row_offset = int(cur.get("row_offset", 0))
        self.tokens_emitted = int(cur.get("tokens_emitted", 0))
        self.exhausted = bool(cur.get("exhausted", False)) or (self.file_idx >= len(self.files))
        self._iter: Iterator[tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None = None
        if not self.exhausted:
            self._iter = self._stream_from_cursor()

    def _prefetch_next(self, idx: int) -> None:
        if idx < len(self.files):
            nxt = self.files[idx]
            if nxt.local_override is None and nxt.size <= TWO_GIB:
                self.prefetcher.submit(self.source_key, self.repo_id, idx, nxt)

    def _iter_parquet_file(
        self, f_idx: int, entry: ParquetFileEntry, start_rg: int, start_offset: int
    ) -> Iterator[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
        use_range = entry.local_override is None and entry.size > TWO_GIB
        remote_handle: Any = None
        prefetched_next = False
        try:
            if use_range:
                if self.hfs is None:
                    from huggingface_hub import HfFileSystem

                    self.hfs = HfFileSystem(token=self.prefetcher.token)
                hf_uri = f"datasets/{self.repo_id}@{entry.revision}/{entry.path}"
                remote_handle = self.hfs.open(hf_uri, "rb")
                pf = pq.ParquetFile(remote_handle)
            else:
                local_path = self.prefetcher.get(self.source_key, self.repo_id, f_idx, entry)
                pf = pq.ParquetFile(local_path)

            available = list(pf.schema_arrow.names)
            read_cols = _select_read_columns(
                self.text_columns, available, format_messages=self.format_messages
            )
            num_rgs = pf.num_row_groups
            num_files = len(self.files)

            for rg in range(start_rg, num_rgs):
                if not use_range and not prefetched_next and rg >= max(0, num_rgs - 2):
                    self._prefetch_next(f_idx + 1)
                    prefetched_next = True
                rg_rows = int(pf.metadata.row_group(rg).num_rows)
                skip = start_offset if rg == start_rg else 0
                if skip >= rg_rows:
                    continue
                emitted_until = skip
                for attempt in range(5):
                    try:
                        row_pos = 0
                        for batch in pf.iter_batches(
                            row_groups=[rg],
                            columns=read_cols,
                            batch_size=self.batch_size,
                            use_threads=False,
                        ):
                            b_len = int(batch.num_rows)
                            if row_pos + b_len <= emitted_until:
                                row_pos += b_len
                                continue
                            if row_pos < emitted_until:
                                batch = batch.slice(emitted_until - row_pos)
                                row_pos = emitted_until
                            rows = batch.to_pylist()
                            if not rows:
                                continue
                            row_cursors: list[dict[str, Any]] = []
                            for local_i in range(len(rows)):
                                next_pos = row_pos + local_i + 1
                                if next_pos < rg_rows:
                                    rc = {
                                        "file_idx": f_idx,
                                        "row_group": rg,
                                        "row_offset": next_pos,
                                        "exhausted": False,
                                    }
                                elif rg + 1 < num_rgs:
                                    rc = {
                                        "file_idx": f_idx,
                                        "row_group": rg + 1,
                                        "row_offset": 0,
                                        "exhausted": False,
                                    }
                                else:
                                    rc = {
                                        "file_idx": f_idx + 1,
                                        "row_group": 0,
                                        "row_offset": 0,
                                        "exhausted": (f_idx + 1 >= num_files),
                                    }
                                row_cursors.append(rc)
                            row_pos += len(rows)
                            emitted_until = row_pos
                            yield rows, row_cursors
                        break
                    except Exception as exc:
                        if not use_range or attempt >= 4:
                            raise
                        delay = float(2**attempt) * random.uniform(0.7, 1.3)
                        print(
                            f"[qna-parquet] Range-read retry {attempt + 1}/5 for {self.source_key}:{entry.path} "
                            f"rg={rg} offset={emitted_until}: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        time.sleep(delay)
                        if remote_handle is not None:
                            try:
                                remote_handle.close()
                            except Exception:
                                pass
                        hf_uri = f"datasets/{self.repo_id}@{entry.revision}/{entry.path}"
                        remote_handle = self.hfs.open(hf_uri, "rb")
                        pf = pq.ParquetFile(remote_handle)
        finally:
            if remote_handle is not None:
                try:
                    remote_handle.close()
                except Exception:
                    pass
            if not use_range:
                self.prefetcher.cleanup_file(self.source_key, f_idx, entry)

    def _stream_from_cursor(self) -> Iterator[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
        if self.file_idx < len(self.files):
            first = self.files[self.file_idx]
            if first.local_override is None and first.size <= TWO_GIB:
                self.prefetcher.submit(self.source_key, self.repo_id, self.file_idx, first)
        for f_idx in range(self.file_idx, len(self.files)):
            entry = self.files[f_idx]
            start_rg = self.row_group if f_idx == self.file_idx else 0
            start_off = self.row_offset if f_idx == self.file_idx else 0
            yield from self._iter_parquet_file(f_idx, entry, start_rg, start_off)
        self.exhausted = True

    def next_batch(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
        if self.exhausted or self._iter is None:
            return None
        try:
            return next(self._iter)
        except StopIteration:
            self.exhausted = True
            return None
