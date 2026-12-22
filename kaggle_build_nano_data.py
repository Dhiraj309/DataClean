#!/usr/bin/env python3
"""Headless Kaggle wrapper for resumable nano data prep & SuperBPE shard packing.

Reads ``HF_TOKEN`` from Kaggle Secrets (or environment fallback), isolates scratch
shards under ``/tmp/nano_data`` so Kaggle's 20 GB working directory never fills,
enables ``HF_XET_HIGH_PERFORMANCE=1``, and invokes ``nano_prepare_data.py`` with
periodic ``zstd`` + ``hf_xet`` commits and O(1) resume after timeout.
"""

from __future__ import annotations

import os
import sys

# Must precede huggingface_hub / datasets imports.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
os.environ.setdefault("HF_HOME", "/tmp/nano_data/hf_cache")
os.environ.setdefault("HF_XET_CACHE", "/tmp/nano_data/hf_xet_cache")

import nano_prepare_data


def _load_kaggle_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        client = UserSecretsClient()
        secret = client.get_secret("HF_TOKEN")
        if secret:
            os.environ["HF_TOKEN"] = str(secret)
            return str(secret)
    except Exception:
        pass
    return None


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    token = _load_kaggle_hf_token()
    if not token and "--synthetic-smoke" not in raw_args:
        print("[kaggle_nano] Warning: HF_TOKEN not found in env or Kaggle Secrets.")

    if "--output-dir" not in raw_args:
        raw_args = ["--output-dir", "/tmp/nano_data", *raw_args]
    if "--compress" not in raw_args:
        raw_args = [*raw_args, "--compress", "zstd"]
    if "--flush-every-shards" not in raw_args:
        raw_args = [*raw_args, "--flush-every-shards", "8"]
    if "--flush-interval-seconds" not in raw_args:
        raw_args = [*raw_args, "--flush-interval-seconds", "300"]

    return nano_prepare_data.main(raw_args)


if __name__ == "__main__":
    raise SystemExit(main())
