#!/usr/bin/env python3
"""Thin optional Kaggle shim that loads HF_TOKEN from Kaggle Secrets if unset.

Forwards all CLI arguments (``--config``, ``--set``, ``--synthetic-smoke``)
directly to ``nano_prepare_data.main``.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")

import nano_prepare_data


def _ensure_kaggle_hf_token() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            os.environ["HF_TOKEN"] = str(secret)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    _ensure_kaggle_hf_token()
    return nano_prepare_data.main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
