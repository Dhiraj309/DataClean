#!/usr/bin/env python3
"""Quality scrubbers, syntax filters, SmolTalk2 allowlists, and eval decontamination.

Shared across Stage 1-4 Q&A data curation and existing DataClean pipelines.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any
import warnings

DEFAULT_EVAL_BENCHMARK_PATH = Path(__file__).resolve().parent / "benchmarks" / "qna_eval_100.json"

# Verified English-only _no_think splits under HuggingFaceTB/smoltalk2 ('SFT').
# Excludes all *_think splits, smoltalk_multilingual_8languages_lang_5_no_think,
# LongAlign_64k_* (~15.3k avg tokens), and aya_dataset_*.
SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST: tuple[str, ...] = (
    "smoltalk_smollm3_everyday_conversations_no_think",
    "smoltalk_smollm3_smol_magpie_ultra_no_think",
    "smoltalk_smollm3_systemchats_30k_no_think",
    "smoltalk_smollm3_smol_summarize_no_think",
    "smoltalk_smollm3_smol_rewrite_no_think",
    "smoltalk_smollm3_explore_instruct_rewriting_no_think",
    "OpenHermes_2.5_no_think",
    "tulu_3_sft_personas_instruction_following_no_think",
    "hermes_function_calling_v1_no_think",
    "xlam_traces_no_think",
    "Mixture_of_Thoughts_science_no_think",
    "OpenThoughts3_1.2M_no_think_no_think",
    "table_gpt_no_think",
)

SMOLTALK2_MID_SPLITS: tuple[str, ...] = (
    "Llama_Nemotron_Post_Training_Dataset_reasoning_r1",
    "OpenThoughts3_1.2M",
)

SMOLTALK2_PREFERENCE_ENGLISH_NO_THINK_SPLITS: tuple[str, ...] = (
    "llama_3.1_tulu_3_8b_preference_mixture_no_think",
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:accept|manage|reject)\s+(?:all\s+)?cookies?|"
    r"this website uses cookies|"
    r"we use cookies|"
    r"(?:please\s+)?enable\s+javascript|"
    r"javascript\s+is\s+(?:required|disabled)|"
    r"privacy\s+policy\s*(?:\||$)|"
    r"terms\s+(?:of\s+(?:use|service)|&\s*conditions)|"
    r"all\s+rights\s+reserved\.?|"
    r"copyright\s*(?:\(c\)|©)\s*\d{4}.*$|"
    r"subscribe\s+to\s+(?:our\s+)?newsletter|"
    r"cookie\s+(?:policy|preferences|settings)|"
    r"skip\s+to\s+(?:main\s+)?content"
    r").*$",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)

_ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "of", "to", "in", "is", "that", "for", "it", "with",
        "as", "on", "are", "was", "be", "by", "this", "from", "or", "an",
        "have", "not", "can", "we", "you", "which", "will", "their", "has",
        "what", "when", "how", "why", "all", "one", "more", "about", "there",
    }
)
_NON_ENGLISH_LATIN_STOPWORDS: frozenset[str] = frozenset(
    {
        # Spanish / Portuguese / Italian / French / German high-frequency markers
        "el", "la", "los", "las", "un", "una", "del", "al", "en", "es", "pero",
        "como", "para", "por", "con", "este", "esta", "estos", "entre", "sobre",
        "tiene", "hacer", "desde", "muy", "más", "mas", "sin", "son", "ser",
        "le", "les", "des", "du", "au", "aux", "une", "dans", "pour", "avec",
        "sur", "qui", "que", "est", "sont", "cette", "nous", "vous", "plus",
        "comme", "mais", "et", "der", "die", "das", "und", "ist", "mit", "ein",
        "eine", "nicht", "auch", "sich", "auf", "dem", "den", "zu", "werden",
        "sind", "ich", "wir", "sie", "che", "non", "per", "sono", "della",
        "delle", "degli", "il", "di", "nel", "alla", "não", "com", "uma", "dos",
        "das", "pelos", "pelas", "muito",
    }
)


def strip_web_boilerplate(text: str) -> str:
    """Remove common cookie, JS-warning, and copyright/footer boilerplate lines."""
    kept_lines: list[str] = []
    for line in str(text).splitlines():
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def duplicate_line_ratio(text: str) -> float:
    """Return fraction of repeated non-empty stripped lines in ``text``."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if len(lines) < 2:
        return 0.0
    return 1.0 - (len(set(lines)) / len(lines))


def repeated_ngram_ratio(text: str, *, n: int = 5) -> float:
    """Return fraction of repeated whitespace/word ``n``-grams in ``text``."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    tokens = str(text).lower().split()
    if len(tokens) < n:
        return 0.0
    total = len(tokens) - n + 1
    grams = {tuple(tokens[i : i + n]) for i in range(total)}
    return 1.0 - (len(grams) / total)


def english_heuristic_score(text: str) -> float:
    """Fast heuristic score in [0.0, 1.0] estimating whether text is clean English.

    Checks both ASCII-Latin dominance among letters (penalizing non-Latin scripts
    or mojibake) and English vs. non-English Latin-script function words when
    enough prose words are present.
    """
    raw = str(text)
    letters = [ch for ch in raw if ch.isalpha()]
    if not letters:
        return 1.0 if raw.strip() else 0.0

    ascii_letters = sum(1 for ch in letters if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    ascii_ratio = ascii_letters / len(letters)
    if ascii_ratio < 0.80:
        return ascii_ratio

    words = [w.lower() for w in _ALPHA_WORD_RE.findall(raw)]
    if len(words) < 12:
        return ascii_ratio

    en_hits = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    foreign_hits = sum(1 for w in words if w in _NON_ENGLISH_LATIN_STOPWORDS)
    total_markers = en_hits + foreign_hits
    if total_markers >= 3:
        stop_score = en_hits / total_markers
        return min(ascii_ratio, stop_score)
    return ascii_ratio


def passes_code_quality_filter(
    text: str,
    *,
    max_line_len: int = 500,
    min_alnum_ratio: float = 0.20,
) -> bool:
    """Reject minified/auto-generated code blobs and punctuation-heavy artifacts."""
    lines = str(text).splitlines()
    if any(len(line) > max_line_len for line in lines):
        return False
    non_ws = "".join(ch for ch in str(text) if not ch.isspace())
    if not non_ws:
        return False
    alnum = sum(1 for ch in non_ws if ch.isalnum())
    return (alnum / len(non_ws)) >= float(min_alnum_ratio)


def passes_python_syntax_filter(text: str) -> bool:
    """Return True if ``text`` compiles cleanly as valid Python syntax."""
    src = str(text)
    if not src.strip() or "\x00" in src:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(src, "<str>", "exec")
        return True
    except (SyntaxError, ValueError, IndentationError, TabError):
        return False


def is_python_source(source_name: str | None = None, *, language: str | None = None) -> bool:
    """Return True when the source metadata indicates Python code."""
    for val in (source_name, language):
        if val and "python" in str(val).lower():
            return True
    return False


def clean_and_filter_document(
    text: str,
    *,
    is_code: bool = False,
    is_python: bool = False,
    min_chars: int = 150,
    min_code_chars: int = 60,
    max_chars: int = 200_000,
    drop_overlong: bool = False,
    max_dup_line_ratio: float = 0.50,
    max_rep_5gram_ratio: float = 0.30,
    min_english_score: float = 0.80,
    max_code_line_len: int = 500,
    min_code_alnum_ratio: float = 0.20,
    check_python_syntax: bool = True,
    language: str | None = None,
    language_score: float | None = None,
) -> str | None:
    """Strip web boilerplate and reject repetitive, non-English, or broken docs."""
    cleaned = strip_web_boilerplate(text) if not is_code else str(text).strip()
    effective_min = int(min_code_chars if is_code else min_chars)
    if len(cleaned) < effective_min:
        return None
    if max_chars > 0 and len(cleaned) > int(max_chars):
        if drop_overlong:
            return None
        cleaned = cleaned[: int(max_chars)].rstrip()
    if duplicate_line_ratio(cleaned) > float(max_dup_line_ratio):
        return None
    if repeated_ngram_ratio(cleaned, n=5) > float(max_rep_5gram_ratio):
        return None

    if is_code:
        if not passes_code_quality_filter(
            cleaned,
            max_line_len=max_code_line_len,
            min_alnum_ratio=min_code_alnum_ratio,
        ):
            return None
        if is_python and check_python_syntax and not passes_python_syntax_filter(cleaned):
            return None
        return cleaned

    if language is not None and language.strip():
        lang_norm = language.strip().lower()
        if not (lang_norm == "en" or lang_norm.startswith("eng")):
            return None
    if language_score is not None:
        if float(language_score) < float(min_english_score):
            return None
    elif english_heuristic_score(cleaned) < float(min_english_score):
        return None
    return cleaned


def estimate_token_count(text: str, tokenizer: Any = None) -> int:
    """Return exact token count when ``tokenizer`` is supplied, else conservative estimate."""
    raw = str(text)
    if not raw:
        return 0
    if tokenizer is not None:
        enc = tokenizer.encode(raw, add_special_tokens=False)
        return len(enc.ids) if hasattr(enc, "ids") else len(enc)
    words = len(raw.split())
    return max(1, int(round(words * 1.35)), (len(raw) + 2) // 3)


def is_allowed_smoltalk2_split(
    split_group: str,
    split_name: str,
    *,
    allow_think: bool = False,
) -> bool:
    """Check whether a ``HuggingFaceTB/smoltalk2`` split matches English-only policies."""
    s = str(split_name).strip()
    if split_group == "Mid":
        return s in SMOLTALK2_MID_SPLITS or (not s.endswith("_think"))
    if split_group == "SFT":
        if s in SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST:
            return True
        if allow_think and not ("multilingual" in s.lower() or "aya_dataset" in s.lower() or "lang_6" in s.lower()):
            return True
        return False
    if split_group == "Preference":
        if s in SMOLTALK2_PREFERENCE_ENGLISH_NO_THINK_SPLITS:
            return True
        return allow_think and "multilingual" not in s.lower()
    return False


def strip_think_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks if present in no-think corpora."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    return _THINK_TAG_RE.sub("", cleaned).strip()


def filter_smoltalk2_mid_conversation(
    turns: Sequence[Mapping[str, Any]],
    *,
    formatted_text: str,
    tokenizer: Any = None,
    max_tokens: int = 3800,
    min_english_score: float = 0.80,
) -> bool:
    """Accept Stage 2 SmolTalk2 Mid rows only if they fit <= 3,800 tokens without mid-<think> truncation."""
    if not turns or not formatted_text.strip():
        return False
    # Fast byte/char pre-check before calling tokenizer.encode
    if tokenizer is not None and len(formatted_text) > max_tokens * 8:
        return False
    tok_len = estimate_token_count(formatted_text, tokenizer=tokenizer)
    if tok_len > int(max_tokens):
        return False
    user_text = " ".join(str(t.get("content", "")) for t in turns if t.get("role") == "user")
    if user_text and english_heuristic_score(user_text) < float(min_english_score):
        return False
    return True


def filter_smoltalk2_sft_trajectory(
    turns: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    max_tokens: int = 4096,
    min_english_score: float = 0.80,
    reject_think_tags: bool = True,
) -> list[dict[str, str]] | None:
    """Enforce English-only, no-<think>, and <= max_tokens limits on Stage 3 SFT turns."""
    cleaned_turns: list[dict[str, str]] = []
    combined_parts: list[str] = []
    has_assistant = False
    for turn in turns:
        role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if reject_think_tags and _THINK_TAG_RE.search(content):
            return None
        if role == "assistant":
            has_assistant = True
        cleaned_turns.append({"role": role, "content": content})
        combined_parts.append(content)

    if not has_assistant or not cleaned_turns:
        return None
    full_text = "\n".join(combined_parts)
    if english_heuristic_score(full_text) < float(min_english_score):
        return None
    if max_tokens > 0 and estimate_token_count(full_text, tokenizer=tokenizer) > int(max_tokens):
        return None
    return cleaned_turns


def normalize_decontam_tokens(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens for n-gram decontamination."""
    return _WORD_TOKEN_RE.findall(str(text).lower())


def build_eval_13gram_index(
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    *,
    extra_texts: Iterable[str] = (),
    ngram_size: int = 13,
) -> tuple[set[tuple[str, ...]], set[str]]:
    """Build (13-gram set, word-bounded normalized substring set) from Q&A eval items."""
    texts: list[str] = [str(t) for t in extra_texts if str(t).strip()]
    exact_prompts: set[str] = set()
    if eval_path is not None:
        target = Path(eval_path).expanduser().resolve()
        if target.is_file():
            payload = json.loads(target.read_text(encoding="utf-8"))
            items = payload.get("items") if isinstance(payload, dict) else payload
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, Mapping):
                        continue
                    prompt = str(item.get("prompt", item.get("question", ""))).strip()
                    if prompt:
                        texts.append(prompt)
                        norm_p = " ".join(normalize_decontam_tokens(prompt))
                        if len(norm_p.split()) >= 4:
                            exact_prompts.add(norm_p)
                    for res in item.get("mock_search_results") or ():
                        if isinstance(res, Mapping):
                            snip = str(res.get("snippet", "")).strip()
                            if snip:
                                texts.append(snip)

    grams: set[tuple[str, ...]] = set()
    for txt in texts:
        toks = normalize_decontam_tokens(txt)
        if len(toks) >= ngram_size:
            for i in range(len(toks) - ngram_size + 1):
                grams.add(tuple(toks[i : i + ngram_size]))
    return grams, exact_prompts


def has_ngram_overlap(
    text: str,
    ngram_index: set[tuple[str, ...]],
    *,
    exact_prompts: set[str] | None = None,
    ngram_size: int = 13,
) -> bool:
    """Return True if ``text`` matches any benchmark 13-gram or word-bounded substring."""
    toks = normalize_decontam_tokens(text)
    if exact_prompts:
        norm = " ".join(toks)
        if norm in exact_prompts:
            return True
        padded_norm = f" {norm} "
        if any(f" {ep} " in padded_norm for ep in exact_prompts):
            return True
    if ngram_index and len(toks) >= ngram_size:
        for i in range(len(toks) - ngram_size + 1):
            if tuple(toks[i : i + ngram_size]) in ngram_index:
                return True
    return False


def normalize_prompt_key(prompt: Any) -> str:
    """Return a whitespace-collapsed lowercase prompt key for deduplication."""
    if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
        parts: list[str] = []
        for turn in prompt:
            if isinstance(turn, Mapping):
                role = str(turn.get("role", "")).strip().lower()
                if role in {"user", "system"}:
                    parts.append(str(turn.get("content", "")))
                    break
        raw = " ".join(parts) if parts else json.dumps(list(prompt), sort_keys=True)
    else:
        raw = str(prompt)
    return " ".join(normalize_decontam_tokens(raw))


def deduplicate_and_decontaminate_sft(
    trajectories: Iterable[Sequence[Mapping[str, Any]]],
    *,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    deduplicate_prompts: bool = True,
    ngram_size: int = 13,
) -> Iterator[list[dict[str, Any]]]:
    """Filter out benchmark 13-gram/substring overlaps and repeated user prompts in SFT."""
    ngram_index, exact_prompts = (
        build_eval_13gram_index(eval_path, ngram_size=ngram_size)
        if decontaminate
        else (set(), set())
    )
    seen_prompts: set[str] = set()
    for turns in trajectories:
        turns_list = [dict(t) for t in turns]
        if not turns_list:
            continue
        full_text = " ".join(str(t.get("content", "")) for t in turns_list)
        if decontaminate and has_ngram_overlap(
            full_text, ngram_index, exact_prompts=exact_prompts, ngram_size=ngram_size
        ):
            continue
        if deduplicate_prompts:
            pkey = normalize_prompt_key(turns_list)
            if pkey and pkey in seen_prompts:
                continue
            if pkey:
                seen_prompts.add(pkey)
        yield turns_list


def deduplicate_and_decontaminate_preferences(
    items: Iterable[Mapping[str, Any]],
    *,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    deduplicate_prompts: bool = True,
    ngram_size: int = 13,
) -> list[dict[str, Any]]:
    """Filter out benchmark overlaps and duplicate prompts in Stage 4 preferences."""
    ngram_index, exact_prompts = (
        build_eval_13gram_index(eval_path, ngram_size=ngram_size)
        if decontaminate
        else (set(), set())
    )
    seen_prompts: set[str] = set()
    kept: list[dict[str, Any]] = []
    for item in items:
        prompt_val = item.get("prompt", "")
        chosen_val = item.get("chosen", "")
        rejected_val = item.get("rejected", "")
        combined = f"{prompt_val} {chosen_val} {rejected_val}"
        if decontaminate and has_ngram_overlap(
            combined, ngram_index, exact_prompts=exact_prompts, ngram_size=ngram_size
        ):
            continue
        if deduplicate_prompts:
            pkey = normalize_prompt_key(prompt_val)
            if pkey and pkey in seen_prompts:
                continue
            if pkey:
                seen_prompts.add(pkey)
        kept.append(dict(item))
    return kept
