"""Two-stage Rust PUA-A SuperBPE tokenizer trainer and sweep for Q&A / nano models.

Ported from ``Dhiraj309/TrainLM`` (``feat/nano-loop-clean`` @ ``d8d031b``,
``src/trainlm/qna/tokenizer.py``) so ``DataClean`` is the single owner of
tokenizer training, validation, and sweep benchmarking.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import logging
from pathlib import Path
import random
import time
from typing import Any
import unicodedata

try:
    from nano_logging import log_stage as _log_stage
except ImportError:  # pragma: no cover - fallback when imported standalone
    def _log_stage(stage: str, message: str, *, level: int = logging.INFO, exc_info: bool = False) -> None:
        print(f"[{stage}] {message}", flush=True)

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SEARCH_OPEN_TOKEN = "<|search|>"
SEARCH_CLOSE_TOKEN = "</|search|>"
PYTHON_OPEN_TOKEN = "<|python|>"
PYTHON_CLOSE_TOKEN = "</|python|>"
TOOL_OUT_OPEN_TOKEN = "<|tool_out|>"
TOOL_OUT_CLOSE_TOKEN = "</|tool_out|>"
END_TOKEN = "<|end|>"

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

QNA_SPECIAL_TOKENS: tuple[str, ...] = QNA_BASE_SPECIAL_TOKENS + QNA_TOOL_TOKENS

# Core special tokens explicitly required to occupy single reserved IDs upfront (v1).
REQUIRED_TOOL_TOKENS: tuple[str, ...] = (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SEARCH_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    PYTHON_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    END_TOKEN,
    PAD_TOKEN,
    EOS_TOKEN,
)

# ---------------------------------------------------------------------------
# SuperBPE v2 (VER-2.3-01): 24 reserved special + slack tokens (IDs 0..23)
# ---------------------------------------------------------------------------
# Notes:
#   - Untrusted <|tool_out|> text must be encoded/parsed with special-token
#     parsing disabled (e.g. llama.cpp `--no-parse-special`).
#   - Custom 16K vocabs still require `--vocab-pre superbpe` or `chkhsh`
#     registration in llama.cpp's `convert_hf_to_gguf.py`.
SYSTEM_TOKEN = "<|system|>"
THINK_OPEN_TOKEN = "<|think|>"
THINK_CLOSE_TOKEN = "</|think|>"
CITE_TOKEN = "<|cite|>"

QNA_V2_EXTRA_TOKENS: tuple[str, ...] = (
    SYSTEM_TOKEN,
    THINK_OPEN_TOKEN,
    THINK_CLOSE_TOKEN,
    CITE_TOKEN,
)

QNA_V2_RESERVED_SLACK_TOKENS: tuple[str, ...] = tuple(
    f"<|reserved_{i}|>" for i in range(7)
)

QNA_V2_SPECIAL_TOKENS: tuple[str, ...] = (
    QNA_SPECIAL_TOKENS + QNA_V2_EXTRA_TOKENS + QNA_V2_RESERVED_SLACK_TOKENS
)

REQUIRED_V2_TOOL_TOKENS: tuple[str, ...] = REQUIRED_TOOL_TOKENS + QNA_V2_EXTRA_TOKENS

SUPERBPE_V2_DIGIT_SPLIT_REGEX = r"(?=(\d{3})+(?!\d))"


def build_superbpe_v2_pre_tokenizer() -> Any:
    """Build llama.cpp LLAMA_VOCAB_PRE_TYPE_SUPERBPE 2-regex pre-tokenizer.

    Uses ``Digits(individual_digits=False)`` (~``\\p{N}+``), right-to-left
    3-digit grouping ``Split(Regex(r'(?=(\\d{3})+(?!\\d))'), 'isolated')``,
    and ``ByteLevel(add_prefix_space=False, use_regex=False)`` with NO newline
    split regex at inference time.
    """
    from tokenizers import Regex, pre_tokenizers

    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=False),
            pre_tokenizers.Split(
                Regex(SUPERBPE_V2_DIGIT_SPLIT_REGEX),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )


def validate_qna_tokenizer(
    tokenizer: Any,
    *,
    required_tokens: Sequence[str] | None = None,
) -> dict[str, int]:
    """Verify every required Q&A and tool token maps to a distinct single token ID."""
    vocab = tokenizer.get_vocab()
    check_tokens = REQUIRED_TOOL_TOKENS if required_tokens is None else tuple(required_tokens)
    token_ids: dict[str, int] = {}
    seen_ids: dict[int, str] = {}
    for token in check_tokens:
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
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Persist tokenizer files plus explicit special-token ID metadata."""
    resolved = token_ids if token_ids is not None else validate_qna_tokenizer(tokenizer)
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(target)
    meta: dict[str, Any] = {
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
    if extra_meta:
        meta.update(extra_meta)
    (target / "qna_special_tokens.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def build_qna_bpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a compact byte-level BPE tokenizer with reserved tool special tokens upfront."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError(
            "Building a Q&A BPE tokenizer requires 'tokenizers' and 'transformers'. "
            "Install optional pretraining extras (e.g. `pip install tokenizers transformers`)."
        ) from exc

    backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=list(QNA_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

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


def build_qna_superbpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 16384,
    stage1_ratio: float = 0.8,
    min_frequency: int = 2,
    stage2_max_tokens: int | None = 8_000_000,
    encode_batch_size: int = 512,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a two-stage SuperBPE tokenizer with reserved tool special tokens.

    Stage 1 trains a standard whitespace-isolated ByteLevel BPE up to
    ``int(vocab_size * stage1_ratio)``. Stage 2 inherits Stage 1's exact vocab
    and merge table and continues BPE merging across whitespace boundaries in
    Rust via the Supplementary PUA-A (``U+F0000 + tid``) mapping up to
    ``vocab_size`` (aligned to 128).
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")
    if vocab_size % 128 != 0:
        raise ValueError("vocab_size must be a multiple of 128 for SuperBPE.")
    if not (0.1 <= float(stage1_ratio) <= 0.99):
        raise ValueError("stage1_ratio must be in [0.1, 0.99].")
    try:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError(
            "Building a Q&A SuperBPE tokenizer requires 'tokenizers' and 'transformers'."
        ) from exc

    corpus = [str(t) for t in texts if str(t)]
    if not corpus:
        raise ValueError("At least one non-empty training text is required.")

    stage1_vocab_size = max(512, min(vocab_size - 1, int(vocab_size * float(stage1_ratio))))
    if stage1_vocab_size <= len(QNA_SPECIAL_TOKENS) + 256:
        stage1_vocab_size = min(vocab_size - 1, len(QNA_SPECIAL_TOKENS) + 256)

    # Stage 1: standard whitespace-isolated ByteLevel BPE
    t_s1 = time.monotonic()
    _log_stage(
        "TOKENIZER",
        f"Stage1 START docs={len(corpus)} target_vocab={stage1_vocab_size} min_freq={min_frequency}",
    )
    s1_backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    s1_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    s1_backend.decoder = decoders.ByteLevel()
    s1_trainer = trainers.BpeTrainer(
        vocab_size=stage1_vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=list(QNA_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    s1_backend.train_from_iterator(corpus, trainer=s1_trainer)

    s1_json = json.loads(s1_backend.to_str())
    vocab: dict[str, int] = dict(s1_json["model"]["vocab"])
    raw_merges = s1_json["model"]["merges"]
    merges: list[tuple[str, str]] = [
        tuple(m.split(" ", 1)) if isinstance(m, str) else (m[0], m[1])
        for m in raw_merges
    ]
    _log_stage(
        "TOKENIZER",
        f"Stage1 END vocab={len(vocab)} merges={len(merges)} elapsed_s={time.monotonic() - t_s1:.2f}",
    )

    # Stage 2: relax whitespace barrier and train remaining merges in Rust by mapping
    # each non-special Stage-1 token ID to a unique Supplementary PUA-A codepoint
    # (U+F0000 + tid), splitting only on special tokens / newlines so merges never
    # absorb special tokens.
    PUA_BASE = 0xF0000
    special_set = set(QNA_SPECIAL_TOKENS)
    special_id_set = {vocab[tok] for tok in QNA_SPECIAL_TOKENS if tok in vocab}
    id_to_tok: dict[int, str] = {tid: tok for tok, tid in vocab.items()}
    max_tid = max(id_to_tok.keys(), default=0)

    # Precomputed C-speed lookup table:
    # - special token ID -> "\n" (barrier, dropped on split)
    # - newline token ID ("Ċ") -> PUA char + "\n" (kept at segment end, then barrier)
    # - normal token ID -> single PUA char
    pua_lut: list[str] = [""] * (max_tid + 1)
    for tid, tok_str in id_to_tok.items():
        if tid in special_id_set or tok_str in special_set:
            pua_lut[tid] = "\n"
        elif "Ċ" in tok_str:
            pua_lut[tid] = chr(PUA_BASE + tid) + "\n"
        else:
            pua_lut[tid] = chr(PUA_BASE + tid)

    tok_cap = int(stage2_max_tokens) if (stage2_max_tokens is not None and stage2_max_tokens > 0) else None
    batch_sz = max(1, int(encode_batch_size))
    pua_segments: list[str] = []
    present_pua: set[str] = set()
    total_s1_tokens = 0
    docs_encoded = 0

    t_pua = time.monotonic()
    last_log_t = t_pua
    # Deterministically shuffle a copy before Stage1->PUA truncation so minority
    # sources (dclm, cosmopedia_v2) contribute proportionally under stage2_max_tokens.
    pua_corpus = list(corpus)
    random.Random(int(seed)).shuffle(pua_corpus)
    _log_stage(
        "TOKENIZER",
        f"Stage1->PUA encode START docs={len(pua_corpus)} batch_size={batch_sz} "
        f"stage2_max_tokens={tok_cap} seed={seed}",
    )
    for start in range(0, len(pua_corpus), batch_sz):
        chunk = pua_corpus[start : start + batch_sz]
        encs = s1_backend.encode_batch(chunk, add_special_tokens=False)
        for enc in encs:
            ids = enc.ids
            if not ids:
                continue
            total_s1_tokens += len(ids)
            joined = "".join(map(pua_lut.__getitem__, ids))
            for seg in joined.split("\n"):
                if len(seg) >= 2:
                    pua_segments.append(seg)
                    present_pua.update(seg)
            if tok_cap is not None and total_s1_tokens >= tok_cap:
                break
        docs_encoded += len(chunk)
        now = time.monotonic()
        if (now - last_log_t) >= 2.0 or (tok_cap is not None and total_s1_tokens >= tok_cap):
            el = max(1e-6, now - t_pua)
            _log_stage(
                "TOKENIZER",
                f"Stage1->PUA encode PROGRESS docs={docs_encoded}/{len(corpus)} "
                f"rate={docs_encoded / el:.0f}_docs/s tokens={total_s1_tokens} "
                f"segments={len(pua_segments)} elapsed_s={el:.2f}",
            )
            last_log_t = now
        if tok_cap is not None and total_s1_tokens >= tok_cap:
            break

    pua_elapsed = time.monotonic() - t_pua
    _log_stage(
        "TOKENIZER",
        f"Stage1->PUA encode END docs={docs_encoded} tokens={total_s1_tokens} "
        f"segments={len(pua_segments)} alphabet={len(present_pua)} elapsed_s={pua_elapsed:.2f}",
    )

    # Free Stage 1 backend/JSON before allocating Stage 2 Rust BpeTrainer tables.
    del s1_backend, s1_json

    num_new_merges = max(0, vocab_size - len(vocab))
    if pua_segments and num_new_merges > 0:
        # Request extra merge slack so PUA pairs that collide on an existing
        # ByteLevel string (e.g. "Ġa"+"bc" vs "Ġab"+"c") are refilled by real
        # Stage 2 merges instead of leaving vocab 1-3 tokens short of vocab_size.
        merge_slack = min(512, max(64, num_new_merges // 4))
        t_s2 = time.monotonic()
        _log_stage(
            "TOKENIZER",
            f"Stage2(Rust-PUA) START segments={len(pua_segments)} new_merges_target={num_new_merges} slack={merge_slack}",
        )
        s2_rust = Tokenizer(models.BPE())
        s2_rust.pre_tokenizer = pre_tokenizers.Split(pattern="\n", behavior="removed")
        s2_rust_trainer = trainers.BpeTrainer(
            vocab_size=len(present_pua) + num_new_merges + merge_slack,
            min_frequency=max(1, int(min_frequency)),
            initial_alphabet=sorted(present_pua),
        )
        s2_rust.train_from_iterator(pua_segments, trainer=s2_rust_trainer)
        del pua_segments

        s2_rust_json = json.loads(s2_rust.to_str())
        del s2_rust
        s2_raw_merges = s2_rust_json["model"]["merges"]
        _log_stage(
            "TOKENIZER",
            f"Stage2(Rust-PUA) END raw_merges={len(s2_raw_merges)} elapsed_s={time.monotonic() - t_s2:.2f}",
        )
        pua_to_tok: dict[str, str] = {
            chr(PUA_BASE + tid): tok_str for tid, tok_str in id_to_tok.items()
        }
        skipped_collisions = 0
        for raw_m in s2_raw_merges:
            if len(vocab) >= vocab_size:
                break
            if isinstance(raw_m, str):
                pa, pb = raw_m.split(" ", 1)
            else:
                pa, pb = raw_m[0], raw_m[1]
            tok_a = pua_to_tok.get(pa)
            tok_b = pua_to_tok.get(pb)
            if tok_a is None or tok_b is None:
                continue
            merged_tok = tok_a + tok_b
            pua_to_tok[pa + pb] = merged_tok
            if merged_tok in vocab or merged_tok in special_set:
                skipped_collisions += 1
                continue
            vocab[merged_tok] = len(vocab)
            merges.append((tok_a, tok_b))
        if skipped_collisions > 0 or len(vocab) != vocab_size:
            _log_stage(
                "TOKENIZER",
                f"Stage2 assembly vocab={len(vocab)}/{vocab_size} skipped_collisions={skipped_collisions}",
            )

    s2_backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=UNK_TOKEN))
    s2_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    s2_backend.decoder = decoders.ByteLevel()
    s2_backend.add_special_tokens([AddedToken(tok, special=True) for tok in QNA_SPECIAL_TOKENS])

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=s2_backend,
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


def build_qna_superbpe_v2_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 16384,
    stage1_ratio: float = 0.90,
    min_frequency: int = 2,
    stage2_max_tokens: int | None = 8_000_000,
    max_piece_bytes: int = 64,
    encode_batch_size: int = 512,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a SuperBPE v2 tokenizer (VER-2.3-01) with llama.cpp SUPERBPE parity.

    Differences from v1 ``build_qna_superbpe_tokenizer``:
      - Reserves 24 special + slack tokens (``QNA_V2_SPECIAL_TOKENS``, IDs 0..23).
      - Uses R2L 3-digit grouping during both Stage 1 and final inference.
      - Final backend uses ``build_superbpe_v2_pre_tokenizer()`` matching
        ``LLAMA_VOCAB_PRE_TYPE_SUPERBPE`` (NO newline split regex at inference).
      - Enforces a ``\\n`` barrier during Stage 2 merge training and caps every
        merged piece at ``max_piece_bytes`` UTF-8 bytes (refilled from slack).
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")
    if vocab_size % 128 != 0:
        raise ValueError("vocab_size must be a multiple of 128 for SuperBPE.")
    if not (0.1 <= float(stage1_ratio) <= 0.99):
        raise ValueError("stage1_ratio must be in [0.1, 0.99].")
    if isinstance(max_piece_bytes, bool) or not isinstance(max_piece_bytes, int) or max_piece_bytes < 8:
        raise ValueError("max_piece_bytes must be an integer >= 8.")
    try:
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError(
            "Building a Q&A SuperBPE v2 tokenizer requires 'tokenizers' and 'transformers'."
        ) from exc

    corpus = [str(t) for t in texts if str(t)]
    if not corpus:
        raise ValueError("At least one non-empty training text is required.")

    v2_specials = list(QNA_V2_SPECIAL_TOKENS)
    v2_additional = list(QNA_TOOL_TOKENS + QNA_V2_EXTRA_TOKENS + QNA_V2_RESERVED_SLACK_TOKENS)

    stage1_vocab_size = max(512, min(vocab_size - 1, int(vocab_size * float(stage1_ratio))))
    if stage1_vocab_size <= len(v2_specials) + 256:
        stage1_vocab_size = min(vocab_size - 1, len(v2_specials) + 256)

    # Stage 1: whitespace-isolated ByteLevel BPE WITH R2L 3-digit grouping so
    # Stage 1 never learns merges across 3-digit numeric boundaries.
    t_s1 = time.monotonic()
    _log_stage(
        "TOKENIZER",
        f"Stage1(v2) START docs={len(corpus)} target_vocab={stage1_vocab_size} "
        f"specials={len(v2_specials)} min_freq={min_frequency}",
    )
    s1_backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    s1_backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=False),
            pre_tokenizers.Split(
                Regex(SUPERBPE_V2_DIGIT_SPLIT_REGEX),
                behavior="isolated",
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    s1_backend.decoder = decoders.ByteLevel()
    s1_trainer = trainers.BpeTrainer(
        vocab_size=stage1_vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=v2_specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        max_token_length=int(max_piece_bytes),
    )
    s1_backend.train_from_iterator(corpus, trainer=s1_trainer)

    s1_json = json.loads(s1_backend.to_str())
    vocab: dict[str, int] = dict(s1_json["model"]["vocab"])
    raw_merges = s1_json["model"]["merges"]
    merges: list[tuple[str, str]] = [
        tuple(m.split(" ", 1)) if isinstance(m, str) else (m[0], m[1])
        for m in raw_merges
    ]
    _log_stage(
        "TOKENIZER",
        f"Stage1(v2) END vocab={len(vocab)} merges={len(merges)} elapsed_s={time.monotonic() - t_s1:.2f}",
    )

    PUA_BASE = 0xF0000
    special_set = set(v2_specials)
    special_id_set = {vocab[tok] for tok in v2_specials if tok in vocab}
    id_to_tok: dict[int, str] = {tid: tok for tok, tid in vocab.items()}
    max_tid = max(id_to_tok.keys(), default=0)

    # Precomputed C-speed lookup table:
    # - special token ID -> "\n" (barrier, dropped on split)
    # - newline token ID ("Ċ") -> PUA char + "\n" (barrier after newline)
    # - normal token ID -> single PUA char
    pua_lut: list[str] = [""] * (max_tid + 1)
    for tid, tok_str in id_to_tok.items():
        if tid in special_id_set or tok_str in special_set:
            pua_lut[tid] = "\n"
        elif "Ċ" in tok_str:
            pua_lut[tid] = chr(PUA_BASE + tid) + "\n"
        else:
            pua_lut[tid] = chr(PUA_BASE + tid)

    tok_cap = int(stage2_max_tokens) if (stage2_max_tokens is not None and stage2_max_tokens > 0) else None
    batch_sz = max(1, int(encode_batch_size))
    pua_segments: list[str] = []
    present_pua: set[str] = set()
    total_s1_tokens = 0
    docs_encoded = 0

    t_pua = time.monotonic()
    last_log_t = t_pua
    pua_corpus = list(corpus)
    random.Random(int(seed)).shuffle(pua_corpus)
    _log_stage(
        "TOKENIZER",
        f"Stage1->PUA(v2) encode START docs={len(pua_corpus)} batch_size={batch_sz} "
        f"stage2_max_tokens={tok_cap} seed={seed}",
    )
    for start in range(0, len(pua_corpus), batch_sz):
        chunk = pua_corpus[start : start + batch_sz]
        encs = s1_backend.encode_batch(chunk, add_special_tokens=False)
        for enc in encs:
            ids = enc.ids
            if not ids:
                continue
            total_s1_tokens += len(ids)
            joined = "".join(map(pua_lut.__getitem__, ids))
            for seg in joined.split("\n"):
                if len(seg) >= 2:
                    pua_segments.append(seg)
                    present_pua.update(seg)
            if tok_cap is not None and total_s1_tokens >= tok_cap:
                break
        docs_encoded += len(chunk)
        now = time.monotonic()
        if (now - last_log_t) >= 2.0 or (tok_cap is not None and total_s1_tokens >= tok_cap):
            el = max(1e-6, now - t_pua)
            _log_stage(
                "TOKENIZER",
                f"Stage1->PUA(v2) encode PROGRESS docs={docs_encoded}/{len(corpus)} "
                f"rate={docs_encoded / el:.0f}_docs/s tokens={total_s1_tokens} "
                f"segments={len(pua_segments)} elapsed_s={el:.2f}",
            )
            last_log_t = now
        if tok_cap is not None and total_s1_tokens >= tok_cap:
            break

    _log_stage(
        "TOKENIZER",
        f"Stage1->PUA(v2) encode END docs={docs_encoded} tokens={total_s1_tokens} "
        f"segments={len(pua_segments)} alphabet={len(present_pua)} elapsed_s={time.monotonic() - t_pua:.2f}",
    )

    del s1_backend, s1_json

    num_new_merges = max(0, vocab_size - len(vocab))
    if pua_segments and num_new_merges > 0:
        merge_slack = min(1024, max(128, num_new_merges // 2))
        t_s2 = time.monotonic()
        _log_stage(
            "TOKENIZER",
            f"Stage2(v2,Rust-PUA) START segments={len(pua_segments)} "
            f"new_merges_target={num_new_merges} slack={merge_slack} max_piece_bytes={max_piece_bytes}",
        )
        s2_rust = Tokenizer(models.BPE())
        s2_rust.pre_tokenizer = pre_tokenizers.Split(pattern="\n", behavior="removed")
        s2_rust_trainer = trainers.BpeTrainer(
            vocab_size=len(present_pua) + num_new_merges + merge_slack,
            min_frequency=max(1, int(min_frequency)),
            initial_alphabet=sorted(present_pua),
        )
        s2_rust.train_from_iterator(pua_segments, trainer=s2_rust_trainer)
        del pua_segments

        s2_rust_json = json.loads(s2_rust.to_str())
        del s2_rust
        s2_raw_merges = s2_rust_json["model"]["merges"]
        _log_stage(
            "TOKENIZER",
            f"Stage2(v2,Rust-PUA) END raw_merges={len(s2_raw_merges)} elapsed_s={time.monotonic() - t_s2:.2f}",
        )
        pua_to_tok: dict[str, str] = {
            chr(PUA_BASE + tid): tok_str for tid, tok_str in id_to_tok.items()
        }
        skipped_collisions = 0
        skipped_too_long = 0
        skipped_missing_parent = 0
        for raw_m in s2_raw_merges:
            if len(vocab) >= vocab_size:
                break
            if isinstance(raw_m, str):
                pa, pb = raw_m.split(" ", 1)
            else:
                pa, pb = raw_m[0], raw_m[1]
            tok_a = pua_to_tok.get(pa)
            tok_b = pua_to_tok.get(pb)
            if tok_a is None or tok_b is None:
                skipped_missing_parent += 1
                continue
            merged_tok = tok_a + tok_b
            # In HF ByteLevel, each mapped codepoint represents exactly 1 raw UTF-8 byte.
            if len(merged_tok) > max_piece_bytes:
                skipped_too_long += 1
                continue
            if merged_tok in special_set:
                skipped_collisions += 1
                continue
            pua_to_tok[pa + pb] = merged_tok
            if merged_tok in vocab:
                skipped_collisions += 1
                continue
            vocab[merged_tok] = len(vocab)
            merges.append((tok_a, tok_b))
        _log_stage(
            "TOKENIZER",
            f"Stage2(v2) assembly vocab={len(vocab)}/{vocab_size} "
            f"skipped_collisions={skipped_collisions} skipped_too_long={skipped_too_long} "
            f"skipped_missing_parent={skipped_missing_parent}",
        )

    s2_backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=UNK_TOKEN))
    s2_backend.pre_tokenizer = build_superbpe_v2_pre_tokenizer()
    s2_backend.decoder = decoders.ByteLevel()
    s2_backend.add_special_tokens([AddedToken(tok, special=True) for tok in v2_specials])

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=s2_backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        additional_special_tokens=v2_additional,
    )
    token_ids = validate_qna_tokenizer(tokenizer, required_tokens=QNA_V2_SPECIAL_TOKENS)

    if output_dir is not None:
        save_qna_tokenizer(
            tokenizer,
            output_dir,
            token_ids=token_ids,
            extra_meta={
                "tokenizer_version": "v2",
                "pre_tokenizer_type": "LLAMA_VOCAB_PRE_TYPE_SUPERBPE",
                "max_piece_bytes": int(max_piece_bytes),
                "digit_split_regex": SUPERBPE_V2_DIGIT_SPLIT_REGEX,
                "notes": (
                    "Encode untrusted <|tool_out|> text with --no-parse-special; "
                    "pass --vocab-pre superbpe or register chkhsh in llama.cpp convert_hf_to_gguf.py."
                ),
            },
        )

    return tokenizer


def count_cross_whitespace_merges(tokenizer: Any) -> int:
    """Count vocab tokens containing an interior ByteLevel space (``Ġ``) between non-whitespace."""
    vocab = tokenizer.get_vocab()
    special_set = set(QNA_SPECIAL_TOKENS)
    ws_chars = "ĠĊčĉ"
    count = 0
    for tok in vocab:
        if tok in special_set:
            continue
        # Strip leading/trailing ByteLevel whitespace (space/newline/CR/tab) so
        # whitespace-only tokens like "ĠĠĊ" or "ĊĠĊ" are not miscounted as xws merges.
        trimmed = tok.strip(ws_chars)
        if "Ġ" in trimmed:
            count += 1
    return count


def run_tokenizer_sweep(
    train_docs: Sequence[str],
    eval_docs: Sequence[str],
    *,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    stage1_ratios: Sequence[float] = (0.80, 0.90),
    seed: int = 42,
    output_json: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train BPE + SuperBPE variants on identical text and report bytes/token & invariants."""
    train_list = [str(d) for d in train_docs if str(d)]
    eval_list = [str(d) for d in eval_docs if str(d)]
    if not train_list:
        raise ValueError("train_docs must contain at least one non-empty document.")
    if not eval_list:
        raise ValueError("eval_docs must contain at least one non-empty document.")

    eval_bytes = sum(len(d.encode("utf-8")) for d in eval_list)
    variants: list[tuple[str, float | None]] = [("bpe", None)]
    for ratio in stage1_ratios:
        variants.append((f"superbpe_{ratio:.2f}", float(ratio)))

    results: dict[str, Any] = {}
    out_root = Path(output_dir).expanduser().resolve() if output_dir is not None else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    for name, ratio in variants:
        t0 = time.perf_counter()
        tok_out = (out_root / name) if out_root is not None else None
        if ratio is None:
            tok = build_qna_bpe_tokenizer(
                train_list,
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                output_dir=tok_out,
            )
        else:
            tok = build_qna_superbpe_tokenizer(
                train_list,
                vocab_size=vocab_size,
                stage1_ratio=ratio,
                min_frequency=min_frequency,
                seed=seed,
                output_dir=tok_out,
            )
        elapsed = time.perf_counter() - t0

        # Validate all QNA_SPECIAL_TOKENS encode as single unique IDs.
        vocab = tok.get_vocab()
        special_ids: dict[str, int] = {}
        special_ok = True
        for st in QNA_SPECIAL_TOKENS:
            enc = tok.encode(st, add_special_tokens=False)
            if st not in vocab or enc != [int(vocab[st])]:
                special_ok = False
            else:
                special_ids[st] = int(vocab[st])

        # Encode/decode round-trip check (allowing NFC-equivalent matches).
        roundtrip_exact = True
        roundtrip_nfc = True
        total_eval_tokens = 0
        for doc in eval_list:
            ids = tok.encode(doc, add_special_tokens=False)
            total_eval_tokens += len(ids)
            decoded = tok.decode(ids, skip_special_tokens=False)
            if decoded != doc:
                roundtrip_exact = False
                if unicodedata.normalize("NFC", decoded) != unicodedata.normalize("NFC", doc):
                    roundtrip_nfc = False

        bpt = (eval_bytes / total_eval_tokens) if total_eval_tokens > 0 else 0.0
        entry = {
            "name": name,
            "stage1_ratio": ratio,
            "vocab_target": int(vocab_size),
            "vocab_actual": int(len(tok)),
            "cross_whitespace_merges": int(count_cross_whitespace_merges(tok)),
            "elapsed_seconds": round(elapsed, 4),
            "eval_utf8_bytes": int(eval_bytes),
            "eval_tokens": int(total_eval_tokens),
            "heldout_bytes_per_token": round(bpt, 4),
            "roundtrip_exact": roundtrip_exact,
            "roundtrip_nfc_ok": roundtrip_nfc,
            "special_tokens_ok": special_ok,
            "special_token_count": len(special_ids),
        }
        results[name] = entry
        _log_stage(
            "TOKENIZER",
            f"variant={name} vocab={entry['vocab_actual']} "
            f"xws_merges={entry['cross_whitespace_merges']} "
            f"bytes/tok={entry['heldout_bytes_per_token']:.4f} "
            f"rt_exact={roundtrip_exact} rt_nfc={roundtrip_nfc} "
            f"special_ok={special_ok} elapsed_s={elapsed:.2f} "
            f"out_dir={tok_out}",
        )

    payload = {
        "vocab_size": int(vocab_size),
        "min_frequency": int(min_frequency),
        "train_doc_count": len(train_list),
        "eval_doc_count": len(eval_list),
        "eval_utf8_bytes": int(eval_bytes),
        "variants": results,
    }
    if output_json is not None:
        out_path = Path(output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


__all__ = [
    "ASSISTANT_TOKEN",
    "BOS_TOKEN",
    "CITE_TOKEN",
    "END_TOKEN",
    "EOS_TOKEN",
    "PAD_TOKEN",
    "PYTHON_CLOSE_TOKEN",
    "PYTHON_OPEN_TOKEN",
    "QNA_BASE_SPECIAL_TOKENS",
    "QNA_SPECIAL_TOKENS",
    "QNA_TOOL_TOKENS",
    "QNA_V2_EXTRA_TOKENS",
    "QNA_V2_RESERVED_SLACK_TOKENS",
    "QNA_V2_SPECIAL_TOKENS",
    "REQUIRED_TOOL_TOKENS",
    "REQUIRED_V2_TOOL_TOKENS",
    "SEARCH_CLOSE_TOKEN",
    "SEARCH_OPEN_TOKEN",
    "SUPERBPE_V2_DIGIT_SPLIT_REGEX",
    "SYSTEM_TOKEN",
    "THINK_CLOSE_TOKEN",
    "THINK_OPEN_TOKEN",
    "TOOL_OUT_CLOSE_TOKEN",
    "TOOL_OUT_OPEN_TOKEN",
    "UNK_TOKEN",
    "USER_TOKEN",
    "build_qna_bpe_tokenizer",
    "build_qna_superbpe_tokenizer",
    "build_qna_superbpe_v2_tokenizer",
    "build_superbpe_v2_pre_tokenizer",
    "count_cross_whitespace_merges",
    "run_tokenizer_sweep",
    "save_qna_tokenizer",
    "validate_qna_tokenizer",
]
