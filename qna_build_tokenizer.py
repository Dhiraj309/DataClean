#!/usr/bin/env python3
"""Multi-core 32k Q&A BPE tokenizer trainer matching TrainLM's exact special-token IDs.

Samples from DataClean's Stage 1 65/15/12/8 English mix, buffers texts so
Hugging Face `tokenizers` (Rayon) saturates all CPU cores during BPE training,
validates all 11 required Q&A tool/chat tokens, and optionally uploads to HF Hub.
"""
from __future__ import annotations

import os

# Guard against libtpu autoloading and enable Rayon multi-core BPE training
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("PJRT_DEVICE", "CPU")
os.environ.setdefault("TPU_SKIP_MDS_QUERY", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, os.cpu_count() or 1)))

import argparse
from collections.abc import Iterable
import json
import logging
from pathlib import Path
import queue
import tempfile
import threading
import time
from typing import Any

for _noisy in ("httpx", "httpcore", "huggingface_hub", "datasets", "fsspec", "urllib3", "transformers"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

from qna_prepare_data import (
    ASSISTANT_TOKEN,
    BOS_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    REQUIRED_TOOL_TOKENS,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
    build_stage1_21b_sources,
    stream_weighted_corpus,
)
from qna_shard_writer import enable_hf_xet

QNA_BASE_SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
)

QNA_TOOL_TOKENS: tuple[str, ...] = (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SEARCH_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    PYTHON_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    END_TOKEN,
)

# Exact 13-token upfront order matching TrainLM/src/trainlm/qna/tokenizer.py
QNA_SPECIAL_TOKENS: tuple[str, ...] = QNA_BASE_SPECIAL_TOKENS + QNA_TOOL_TOKENS


def _builtin_seed_texts() -> list[str]:
    return [
        "Language models learn statistical structure across code, science, and prose.",
        "RMSNorm stabilizes transformer activations across residual blocks.",
        "Python expressions can count characters accurately: strawberry has three r letters.",
        "Web search retrieves concise snippets when questions depend on external facts.",
        "If search snippets do not confirm an answer, abstain honestly rather than guessing.",
        "Grouped-query attention reduces KV cache footprint during long-context decoding.",
        "Packed binary shards store contiguous uint32 token IDs with uint64 document offsets.",
        "def solve(values: list[int]) -> int:\n    return sum(v * v for v in values)\n",
    ] * 64


def validate_qna_tokenizer(tokenizer: Any) -> dict[str, int]:
    """Verify every required Q&A and tool token maps to a distinct single token ID."""
    vocab = tokenizer.get_vocab()
    token_ids: dict[str, int] = {}
    seen_ids: dict[int, str] = {}
    for token in REQUIRED_TOOL_TOKENS:
        if token not in vocab:
            raise ValueError(f"Tokenizer is missing reserved special token {token!r}.")
        tok_id = int(vocab[token])
        if tok_id in seen_ids:
            raise ValueError(
                f"Special token {token!r} shares ID {tok_id} with {seen_ids[tok_id]!r}."
            )
        seen_ids[tok_id] = token
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [tok_id]:
            raise ValueError(
                f"Special token {token!r} must encode as single ID [{tok_id}], got {encoded}."
            )
        decoded = tokenizer.decode([tok_id], skip_special_tokens=False)
        if decoded.strip() != token and decoded != token:
            raise ValueError(
                f"Special token ID {tok_id} decoded to {decoded!r}, expected {token!r}."
            )
        token_ids[token] = tok_id
    if getattr(tokenizer, "eos_token_id", None) is None:
        raise ValueError("Tokenizer must define eos_token_id.")
    if getattr(tokenizer, "pad_token_id", None) is None:
        raise ValueError("Tokenizer must define pad_token_id.")
    return token_ids


def save_qna_tokenizer(
    tokenizer: Any,
    output_dir: str | Path,
    *,
    token_ids: dict[str, int] | None = None,
) -> Path:
    """Persist AutoTokenizer-loadable files plus explicit special-token ID metadata."""
    resolved = token_ids if token_ids is not None else validate_qna_tokenizer(tokenizer)
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(target)
    meta = {
        "vocab_size": len(tokenizer),
        "special_tokens": resolved,
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "bos_token_id": (
            int(tokenizer.bos_token_id)
            if getattr(tokenizer, "bos_token_id", None) is not None
            else None
        ),
    }
    (target / "qna_special_tokens.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def build_qna_bpe_tokenizer(
    texts: Iterable[str] | None = None,
    *,
    corpus_files: list[str | Path] | None = None,
    vocab_size: int = 32_768,
    min_frequency: int = 2,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a byte-level BPE tokenizer matching TrainLM's exact special-token IDs."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=list(QNA_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    if corpus_files:
        backend.train([str(Path(p).resolve()) for p in corpus_files], trainer=trainer)
    else:
        if texts is None:
            raise ValueError("Either texts or corpus_files must be provided.")

        def _non_empty_texts() -> Iterable[str]:
            count = 0
            for item in texts:
                text = str(item)
                if text:
                    count += 1
                    yield text
            if count == 0:
                raise ValueError("At least one non-empty training text is required.")

        backend.train_from_iterator(_non_empty_texts(), trainer=trainer)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        additional_special_tokens=list(QNA_TOOL_TOKENS),
    )
    token_ids = validate_qna_tokenizer(tokenizer)

    if output_dir is not None:
        save_qna_tokenizer(tokenizer, output_dir, token_ids=token_ids)

    return tokenizer


def _prefetch_stage1_texts_to_temp_file(
    *,
    max_texts: int,
    seed: int,
    hf_token: str | None,
    include_starcoder: bool,
    tmp_dir: Path,
    batch_size: int = 2048,
) -> Path:
    """Stream Stage 1 65/15/12/8 texts via a background prefetcher into a UTF-8 chunk file."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="qna_tok_corpus_", suffix=".txt", dir=tmp_dir)
    corpus_path = Path(tmp_name)

    sources = build_stage1_21b_sources(include_starcoder=include_starcoder)
    q: queue.Queue[list[str] | BaseException | None] = queue.Queue(maxsize=4)

    def _producer() -> None:
        try:
            buf: list[str] = []
            for text in stream_weighted_corpus(
                sources,
                max_total_documents=max_texts,
                seed=seed,
                hf_token=hf_token,
                enable_quality_filters=True,
                decontaminate_eval=False,
            ):
                cleaned = " ".join(text.splitlines()).strip()
                if cleaned:
                    buf.append(cleaned)
                if len(buf) >= batch_size:
                    q.put(buf)
                    buf = []
            if buf:
                q.put(buf)
        except BaseException as exc:
            q.put(exc)
        finally:
            q.put(None)

    thread = threading.Thread(target=_producer, name="qna-tok-prefetch", daemon=True)
    thread.start()

    written = 0
    t0 = time.monotonic()
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            out.write("\n".join(item) + "\n")
            written += len(item)
            if written % 25_000 < len(item):
                elapsed = max(1e-6, time.monotonic() - t0)
                print(
                    f"[qna-tokenizer] buffered {written:,}/{max_texts:,} texts ({written/elapsed:,.0f} docs/s)",
                    flush=True,
                )
    thread.join()
    if written == 0:
        raise RuntimeError("No training texts were buffered from Stage 1 streams.")
    return corpus_path


def upload_tokenizer_dir(
    local_dir: str | Path,
    *,
    hf_upload_repo: str,
    hf_path_prefix: str = "tokenizer_32k",
    hf_token: str | None = None,
    hf_private: bool = True,
) -> None:
    """Upload trained tokenizer artifacts to Hugging Face Hub via hf_xet."""
    from huggingface_hub import HfApi

    enable_hf_xet()
    token = hf_token.strip() if hf_token and hf_token.strip() else (os.environ.get("HF_TOKEN") or None)
    api = HfApi(token=token)
    api.create_repo(
        repo_id=hf_upload_repo,
        repo_type="dataset",
        private=hf_private,
        exist_ok=True,
    )
    prefix = hf_path_prefix.strip("/")
    api.upload_folder(
        folder_path=str(Path(local_dir).resolve()),
        path_in_repo=prefix,
        repo_id=hf_upload_repo,
        repo_type="dataset",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a 32k Q&A BPE tokenizer with reserved TrainLM tool tokens."
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for tokenizer files.")
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--max-texts", type=int, default=200_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus-file", default=None, help="Optional UTF-8 corpus file (one doc per line).")
    parser.add_argument("--no-starcoder", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Train on built-in seed corpus offline.")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--hf-upload-repo", default=None)
    parser.add_argument("--hf-path-prefix", default="tokenizer_32k")
    parser.add_argument("--hf-private", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enable_hf_xet()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_corpus: Path | None = None
    try:
        if args.dry_run:
            tok = build_qna_bpe_tokenizer(
                _builtin_seed_texts(),
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                output_dir=out_dir,
            )
        elif args.corpus_file is not None:
            corpus_path = Path(args.corpus_file).expanduser().resolve()
            tok = build_qna_bpe_tokenizer(
                corpus_files=[corpus_path],
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                output_dir=out_dir,
            )
        else:
            temp_corpus = _prefetch_stage1_texts_to_temp_file(
                max_texts=int(args.max_texts),
                seed=int(args.seed),
                hf_token=args.hf_token,
                include_starcoder=not args.no_starcoder,
                tmp_dir=out_dir,
            )
            tok = build_qna_bpe_tokenizer(
                corpus_files=[temp_corpus],
                vocab_size=args.vocab_size,
                min_frequency=args.min_frequency,
                output_dir=out_dir,
            )
    finally:
        if temp_corpus is not None and temp_corpus.exists():
            temp_corpus.unlink(missing_ok=True)

    token_ids = validate_qna_tokenizer(tok)
    if args.hf_upload_repo:
        upload_tokenizer_dir(
            out_dir,
            hf_upload_repo=args.hf_upload_repo,
            hf_path_prefix=args.hf_path_prefix,
            hf_token=args.hf_token,
            hf_private=args.hf_private,
        )

    print(
        f"[qna-tokenizer] Saved vocab_size={len(tok)} special_tokens={len(token_ids)} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
