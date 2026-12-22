#!/usr/bin/env python3
"""Thin optional Kaggle shim that loads HF_TOKEN from Kaggle Secrets if unset.

Logs which source supplied ``HF_TOKEN`` (env vs Kaggle Secrets vs missing — never
the value) before forwarding all CLI arguments to ``nano_prepare_data.main``.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")

import nano_prepare_data


def _ensure_kaggle_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return "env:HF_TOKEN"
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            os.environ["HF_TOKEN"] = str(secret)
            return "kaggle_secrets:HF_TOKEN"
    except Exception:
        pass
    return "missing"


def main(argv: list[str] | None = None) -> int:
    source = _ensure_kaggle_hf_token()
    print(f"[kaggle_shim] HF_TOKEN source={source}", flush=True)
    return nano_prepare_data.main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
