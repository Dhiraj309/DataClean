"""Normalization, filtering, cross-dataset dedup, and decontamination for nano pretraining.

Minimal self-contained blocks vendored with attribution from
``Dhiraj309/text-curation`` (commit ``307cbf349bb5a8a9dc7386ded2cdaca8142fa4a6``):
  - ``UnicodeIntegrityBlock`` (``blocks/normalization/unicode_integrity.py``) -> NFC normalization
  - ``EncodingRepairBlock`` (``blocks/normalization/encoding_repair.py``) -> conditional ``ftfy``
  - ``HTMLStructureBlock`` (``blocks/formatting/html_structure.py``) -> HTML artifact stripping
  - ``RedactionBlock`` (``blocks/redaction.py``) -> deterministic PII/secret redaction
  - ``minhash_deduplicate`` (``datasets/advanced/minhash.py``) -> bounded MinHash LSH

Reuses ``DataClean``'s existing ``qna_scrubber.py`` helpers for web boilerplate stripping,
duplicate-line ratio, repeated 5-gram ratio, English heuristic scoring, and 13-gram
decontamination. General English prose is NOT passed through code/Python syntax filters.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import html as html_lib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import unicodedata

from qna_scrubber import (
    build_eval_13gram_index,
    duplicate_line_ratio,
    english_heuristic_score,
    has_ngram_overlap,
    normalize_decontam_tokens,
    repeated_ngram_ratio,
    strip_web_boilerplate,
)

# Optional dependency: ftfy (conditional mojibake repair).
try:
    import ftfy as _ftfy  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - exercised when ftfy is absent
    _ftfy = None


# ---------------------------------------------------------------------------
# Compiled regexes (vendored from Dhiraj309/text-curation @ 307cbf3)
# ---------------------------------------------------------------------------

# Suspicious mojibake markers indicating UTF-8 decoded as Latin-1/Windows-1252.
_MOJIBAKE_HINT_RE = re.compile(
    r"(?:Ã[\x80-\xbf\u00a0-\u00ff]|Â[\x80-\xbf\u00a0-\u00ff]"
    r"|â€[\x80-\xbf\u2000-\u203f™œž˜]|â€™|â€œ|â€\x9d|â€\"|â€\""
    r"|ðŸ|\ufffd|ï»¿)"
)

# Control chars to remove while preserving '\t' (0x09), '\n' (0x0A), '\r' (0x0D).
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b\ufeff]")

# From text-curation blocks/formatting/html_structure.py
_REMOVE_HTML_BLOCK_RE = re.compile(
    r"<(script|style|nav|footer|aside)[^>]*>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s[^<>]*)?>")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# From text-curation blocks/redaction.py
_URL_CREDENTIAL_RE = re.compile(r"(https?://)[^/\s@]+:[^@\s]*@")
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_API_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9_-]{16,}"
    r"|ghp_[A-Za-z0-9_-]{16,}|api_[A-Za-z0-9_-]{16,}|key_[A-Za-z0-9_-]{16,})\b"
)
# Conservative US/international phone number pattern (avoids matching plain years/counts).
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)

_WS_COLLAPSE_RE = re.compile(r"\s+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


# ---------------------------------------------------------------------------
# Filter statistics tracker
# ---------------------------------------------------------------------------

@dataclass
class FilterStats:
    """Exact document counts across normalization, filtering, dedup, and decontamination."""

    seen: int = 0
    kept: int = 0
    dropped_empty: int = 0
    dropped_too_short: int = 0
    dropped_too_long: int = 0
    dropped_boilerplate_empty: int = 0
    dropped_dup_lines: int = 0
    dropped_rep_5gram: int = 0
    dropped_non_english: int = 0
    dropped_exact_dedup: int = 0
    dropped_minhash_dedup: int = 0
    dropped_decontam_sha1: int = 0
    dropped_decontam_13gram: int = 0
    mojibake_repaired: int = 0
    html_stripped: int = 0
    pii_redacted: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    def merge(self, other: "FilterStats") -> None:
        for field_name in self.__dataclass_fields__:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))


# ---------------------------------------------------------------------------
# Normalization & scrubbing primitives
# ---------------------------------------------------------------------------

def normalize_unicode_nfc(text: str) -> str:
    """Apply Unicode NFC normalization (not NFKC) and remove control chars."""
    raw = str(text)
    if not raw:
        return ""
    # Fast path for pure printable ASCII with no control chars.
    if raw.isascii():
        if _CONTROL_CHAR_RE.search(raw):
            return _CONTROL_CHAR_RE.sub("", raw)
        return raw
    normalized = unicodedata.normalize("NFC", raw)
    if _CONTROL_CHAR_RE.search(normalized):
        normalized = _CONTROL_CHAR_RE.sub("", normalized)
    return normalized


def repair_mojibake_conditional(text: str) -> tuple[str, bool]:
    """Repair mojibake via ``ftfy`` only when non-ASCII mojibake hints are present."""
    if not text or text.isascii():
        return text, False
    if _ftfy is None or not _MOJIBAKE_HINT_RE.search(text):
        return text, False
    repaired = _ftfy.fix_text(text)
    return repaired, (repaired != text)


def strip_html_artifacts(text: str) -> tuple[str, bool]:
    """Remove HTML layout/script blocks, comments, and HTML tags while keeping prose."""
    if "<" not in text and "&" not in text:
        return text, False
    original = text
    cleaned = _HTML_COMMENT_RE.sub(" ", text)
    cleaned = _REMOVE_HTML_BLOCK_RE.sub(" ", cleaned)
    if "<" in cleaned:
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    if "&" in cleaned and ";" in cleaned:
        cleaned = html_lib.unescape(cleaned)
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned, (cleaned != original)


def redact_pii(
    text: str,
    *,
    redact_url_credentials: bool = True,
    redact_emails: bool = True,
    redact_api_tokens: bool = True,
    redact_phones: bool = True,
) -> tuple[str, bool]:
    """Deterministically redact URL credentials, emails, API tokens, and phone numbers."""
    original = text
    cleaned = text
    if redact_url_credentials and "://" in cleaned and "@" in cleaned:
        cleaned = _URL_CREDENTIAL_RE.sub(r"\1<REDACTED>@", cleaned)
    if redact_emails and "@" in cleaned:
        cleaned = _EMAIL_RE.sub("<EMAIL>", cleaned)
    if redact_api_tokens and any(
        prefix in cleaned for prefix in ("sk-", "hf_", "ghp_", "api_", "key_")
    ):
        cleaned = _API_TOKEN_RE.sub("<TOKEN>", cleaned)
    if redact_phones and any(ch.isdigit() for ch in cleaned):
        cleaned = _PHONE_RE.sub("<PHONE>", cleaned)
    return cleaned, (cleaned != original)


def clean_nano_document(
    text: str,
    *,
    stats: FilterStats | None = None,
    min_chars: int = 150,
    max_chars: int = 200_000,
    drop_overlong: bool = False,
    max_dup_line_ratio: float = 0.50,
    max_rep_5gram_ratio: float = 0.30,
    min_english_score: float = 0.80,
    language: str | None = None,
    language_score: float | None = None,
    enable_ftfy: bool = True,
    enable_html_strip: bool = True,
    enable_pii_redaction: bool = True,
    enable_boilerplate_strip: bool = True,
) -> str | None:
    """Clean and filter a general English prose document for nano pretraining.

    Applies NFC normalization, conditional ``ftfy`` mojibake repair, HTML artifact
    stripping, PII redaction, web boilerplate removal, repetition checks, and
    English heuristic filtering. Never runs code/Python syntax filters.
    """
    if stats is not None:
        stats.seen += 1

    if not text or not str(text).strip():
        if stats is not None:
            stats.dropped_empty += 1
        return None

    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")

    # 1. Conditional mojibake repair before NFC so fixed chars normalize consistently.
    if enable_ftfy:
        cleaned, did_fix = repair_mojibake_conditional(cleaned)
        if did_fix and stats is not None:
            stats.mojibake_repaired += 1

    # 2. Unicode NFC (not NFKC) + control-char cleanup.
    cleaned = normalize_unicode_nfc(cleaned)

    # 3. HTML artifact stripping.
    if enable_html_strip:
        cleaned, did_html = strip_html_artifacts(cleaned)
        if did_html and stats is not None:
            stats.html_stripped += 1

    # 4. Deterministic PII / secret redaction.
    if enable_pii_redaction:
        cleaned, did_pii = redact_pii(cleaned)
        if did_pii and stats is not None:
            stats.pii_redacted += 1

    # 5. Existing DataClean web boilerplate removal.
    if enable_boilerplate_strip:
        before_bp = cleaned.strip()
        cleaned = strip_web_boilerplate(cleaned)
        if not cleaned and before_bp:
            if stats is not None:
                stats.dropped_boilerplate_empty += 1
            return None
    else:
        cleaned = cleaned.strip()

    # 6. Length bounds.
    if len(cleaned) < int(min_chars):
        if stats is not None:
            stats.dropped_too_short += 1
        return None
    if max_chars > 0 and len(cleaned) > int(max_chars):
        if drop_overlong:
            if stats is not None:
                stats.dropped_too_long += 1
            return None
        cleaned = cleaned[: int(max_chars)].rstrip()

    # 7. Intra-document repetition filters (reusing qna_scrubber.py).
    if duplicate_line_ratio(cleaned) > float(max_dup_line_ratio):
        if stats is not None:
            stats.dropped_dup_lines += 1
        return None
    if repeated_ngram_ratio(cleaned, n=5) > float(max_rep_5gram_ratio):
        if stats is not None:
            stats.dropped_rep_5gram += 1
        return None

    # 8. English language filter (never runs Python/code syntax checks on prose).
    if language is not None and language.strip():
        lang_norm = language.strip().lower()
        if not (lang_norm == "en" or lang_norm.startswith("eng")):
            if stats is not None:
                stats.dropped_non_english += 1
            return None
    if language_score is not None:
        if float(language_score) < float(min_english_score):
            if stats is not None:
                stats.dropped_non_english += 1
            return None
    elif english_heuristic_score(cleaned) < float(min_english_score):
        if stats is not None:
            stats.dropped_non_english += 1
        return None

    if stats is not None:
        stats.kept += 1
    return cleaned


# ---------------------------------------------------------------------------
# Cross-dataset exact & bounded MinHash LSH deduplication
# ---------------------------------------------------------------------------

def normalize_dedup_text(text: str) -> str:
    """Lowercase and collapse whitespace for exact duplicate hashing."""
    return _WS_COLLAPSE_RE.sub(" ", str(text).strip().lower())


def text_dedup_hash(text: str, *, algo: str = "sha1") -> str:
    """Return a deterministic hex digest of normalized document text."""
    norm = normalize_dedup_text(text).encode("utf-8")
    if algo == "blake2b":
        return hashlib.blake2b(norm, digest_size=16).hexdigest()
    return hashlib.sha1(norm).hexdigest()


class ExactTextDeduplicator:
    """Streaming cross-dataset exact hash deduplicator with optional cap."""

    def __init__(self, *, max_entries: int = 0, algo: str = "sha1") -> None:
        self.max_entries = max(0, int(max_entries))
        self.algo = algo
        self._seen: set[str] = set()
        self.duplicates: int = 0

    def is_duplicate(self, text: str) -> bool:
        digest = text_dedup_hash(text, algo=self.algo)
        if digest in self._seen:
            self.duplicates += 1
            return True
        if self.max_entries == 0 or len(self._seen) < self.max_entries:
            self._seen.add(digest)
        return False

    def __len__(self) -> int:
        return len(self._seen)


class BoundedMinHashDeduplicator:
    """Memory-bounded MinHash LSH deduplicator adapted from text-curation.

    Uses fixed-size banded LSH buckets with FIFO eviction once ``max_docs`` is
    reached so RAM stays safely bounded on 30 GB Kaggle CPU runtimes.
    """

    def __init__(
        self,
        *,
        ngram_size: int = 5,
        num_hashes: int = 64,
        num_bands: int = 16,
        threshold: float = 0.80,
        seed: int = 42,
        max_docs: int = 100_000,
    ) -> None:
        if num_hashes % num_bands != 0:
            raise ValueError("num_hashes must be evenly divisible by num_bands.")
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be between 0.0 and 1.0.")
        self.ngram_size = max(1, int(ngram_size))
        self.num_hashes = int(num_hashes)
        self.num_bands = int(num_bands)
        self.rows_per_band = self.num_hashes // self.num_bands
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.max_docs = max(1, int(max_docs))

        self._salts = [f"{self.seed}_{i}".encode("utf-8") for i in range(self.num_hashes)]
        self._buckets: list[dict[bytes, set[int]]] = [{} for _ in range(self.num_bands)]
        self._signatures: dict[int, tuple[int, ...]] = {}
        self._order: deque[int] = deque()
        self._next_id = 0
        self.duplicates = 0

    def _signature(self, text: str) -> tuple[int, ...]:
        words = normalize_decontam_tokens(text)
        if not words:
            return (0,) * self.num_hashes
        n = self.ngram_size
        if len(words) < n:
            shingles = [" ".join(words).encode("utf-8")]
        else:
            shingles = [" ".join(words[i : i + n]).encode("utf-8") for i in range(len(words) - n + 1)]
        # Deduplicate shingles once before hashing.
        unique_shingles = set(shingles)
        sig: list[int] = []
        for salt in self._salts:
            min_hv = min(
                int.from_bytes(hashlib.blake2b(salt + sh, digest_size=8).digest(), "little")
                for sh in unique_shingles
            )
            sig.append(min_hv)
        return tuple(sig)

    def _band_keys(self, sig: tuple[int, ...]) -> list[bytes]:
        r = self.rows_per_band
        keys: list[bytes] = []
        for b in range(self.num_bands):
            chunk = sig[b * r : (b + 1) * r]
            keys.append(b"".join(v.to_bytes(8, "little") for v in chunk))
        return keys

    def _evict_if_needed(self) -> None:
        while len(self._order) >= self.max_docs:
            old_id = self._order.popleft()
            old_sig = self._signatures.pop(old_id, None)
            if old_sig is None:
                continue
            for b, key in enumerate(self._band_keys(old_sig)):
                bucket = self._buckets[b].get(key)
                if bucket is not None:
                    bucket.discard(old_id)
                    if not bucket:
                        del self._buckets[b][key]

    def is_duplicate(self, text: str) -> bool:
        sig = self._signature(text)
        keys = self._band_keys(sig)
        candidates: set[int] = set()
        for b, key in enumerate(keys):
            bucket = self._buckets[b].get(key)
            if bucket:
                candidates.update(bucket)
        for cand_id in candidates:
            cand_sig = self._signatures.get(cand_id)
            if cand_sig is None:
                continue
            matches = sum(1 for a, c in zip(sig, cand_sig) if a == c)
            if (matches / self.num_hashes) >= self.threshold:
                self.duplicates += 1
                return True

        self._evict_if_needed()
        doc_id = self._next_id
        self._next_id += 1
        self._signatures[doc_id] = sig
        self._order.append(doc_id)
        for b, key in enumerate(keys):
            self._buckets[b].setdefault(key, set()).add(doc_id)
        return False


# ---------------------------------------------------------------------------
# Wired decontamination (SHA-1 exact + 13-gram / word-bounded substring)
# ---------------------------------------------------------------------------

class Decontaminator:
    """Checks candidate train/SFT texts against val docs, RL prompts, and eval JSONL."""

    def __init__(
        self,
        *,
        eval_texts: Iterable[str] = (),
        eval_jsonl: str | None = None,
        ngram_size: int = 13,
    ) -> None:
        self.ngram_size = int(ngram_size)
        self._sha1_set: set[str] = set()
        self._ngram_index: set[tuple[str, ...]] = set()
        self._exact_prompts: set[str] = set()

        if eval_jsonl:
            eval_path = Path(eval_jsonl).expanduser().resolve()
            if eval_path.is_file() and eval_path.suffix.lower() == ".jsonl":
                extra: list[str] = []
                with eval_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        raw_line = line.strip()
                        if not raw_line:
                            continue
                        obj = json.loads(raw_line)
                        if isinstance(obj, dict):
                            for key in ("prompt", "question", "text"):
                                val = obj.get(key)
                                if isinstance(val, str) and val.strip():
                                    extra.append(val.strip())
                                    break
                        elif isinstance(obj, str) and obj.strip():
                            extra.append(obj.strip())
                self.add_texts(extra)
            else:
                idx, exact = build_eval_13gram_index(eval_jsonl, ngram_size=self.ngram_size)
                self._ngram_index.update(idx)
                self._exact_prompts.update(exact)

        self.add_texts(eval_texts)

    def add_texts(self, texts: Iterable[str]) -> None:
        n = self.ngram_size
        for raw in texts:
            txt = str(raw).strip()
            if not txt:
                continue
            self._sha1_set.add(text_dedup_hash(txt, algo="sha1"))
            toks = normalize_decontam_tokens(txt)
            if len(toks) >= n:
                for i in range(len(toks) - n + 1):
                    self._ngram_index.add(tuple(toks[i : i + n]))
            elif toks:
                self._exact_prompts.add(" ".join(toks))

    def is_contaminated(self, text: str) -> str | None:
        """Return ``'sha1'``, ``'13gram'``, or ``None`` if clean."""
        if not text:
            return None
        if self._sha1_set and text_dedup_hash(text, algo="sha1") in self._sha1_set:
            return "sha1"
        if (self._ngram_index or self._exact_prompts) and has_ngram_overlap(
            text,
            self._ngram_index,
            exact_prompts=self._exact_prompts,
            ngram_size=self.ngram_size,
        ):
            return "13gram"
        return None


__all__ = [
    "BoundedMinHashDeduplicator",
    "Decontaminator",
    "ExactTextDeduplicator",
    "FilterStats",
    "clean_nano_document",
    "normalize_dedup_text",
    "normalize_unicode_nfc",
    "redact_pii",
    "repair_mojibake_conditional",
    "strip_html_artifacts",
    "text_dedup_hash",
]
