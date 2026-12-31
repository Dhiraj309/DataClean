"""Strict YAML configuration loader, validator, and override resolver for nano_prepare_data."""

from __future__ import annotations

import copy
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import yaml

VALID_STAGES: frozenset[str] = frozenset(
    {
        "tokenizer_sweep",
        "ablation",
        "pretrain",
        "midtrain",
        "anneal",
        "sft",
        "pref",
        "rl",
    }
)

VALID_UNICODE_NORMS: frozenset[str] = frozenset({"NFC", "NFKC", "NFD", "NFKD", "none"})
VALID_MOJIBAKE_MODES: frozenset[str] = frozenset({"conditional_ftfy", "off"})
VALID_DTYPES: frozenset[str] = frozenset({"uint16", "uint32"})
VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})
REQUIRED_SECTIONS: tuple[str, ...] = (
    "run",
    "sources",
    "scrubber",
    "dedup",
    "tokenizer",
    "validation",
    "packing",
    "upload",
)

_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "run": frozenset(
        {
            "stage",
            "seed",
            "output_dir",
            "target_tokens",
            "max_docs",
            "workers",
            "batch_size",
            "log_level",
            "log_interval_seconds",
        }
    ),
    "scrubber": frozenset(
        {
            "unicode_norm",
            "repair_mojibake",
            "strip_html",
            "redact_pii",
            "strip_boilerplate",
            "english_filter",
            "code_filter",
            "min_chars",
            "max_chars",
            "max_dup_line_ratio",
            "max_rep_5gram_ratio",
            "min_english_score",
            "drop_overlong",
        }
    ),
    "dedup": frozenset(
        {
            "exact_hash",
            "minhash",
            "minhash_threshold",
            "minhash_max_docs",
            "decontam_13gram",
            "eval_jsonl",
        }
    ),
    "tokenizer": frozenset(
        {
            "version",
            "variants",
            "vocab_size",
            "stage1_ratio",
            "train_docs",
            "min_frequency",
            "load_from",
        }
    ),
    "validation": frozenset({"max_docs", "target_bytes", "holdout_decontam_jsonl"}),
    "packing": frozenset(
        {
            "dtype",
            "shard_tokens",
            "compress_zstd",
            "zstd_level",
            "flush_every_shards",
            "flush_interval_seconds",
        }
    ),
    "upload": frozenset({"hf_repo", "path_prefix", "private", "token_env"}),
}

_ALLOWED_SOURCE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "repo_id",
        "config",
        "split",
        "text_column",
        "weight",
        "license",
        "path_prefix",
        "role",
        "max_rows",
        "filters",
        "reverse_files",
        "start_file_idx",
        "end_file_idx",
    }
)
_ALLOWED_FILTER_OPS: frozenset[str] = frozenset({"==", "!=", ">=", ">", "<=", "<"})
_ALLOWED_FILTER_AGGS: frozenset[str] = frozenset({"mean", "max", "min"})
_ALLOWED_FILTER_KEYS: frozenset[str] = frozenset({"column", "op", "value", "agg"})

_FORBIDDEN_SECRET_KEYS: frozenset[str] = frozenset(
    {"token", "hf_token", "api_key", "secret", "password", "access_token"}
)

_PATH_SEGMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)(?:\[(\d+)\])?$")
_VARIANT_RE = re.compile(r"^(?:bpe|superbpe|superbpe_(0\.\d+))$")


def _check_no_secret_keys(obj: Any, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_l = str(k).lower()
            full = f"{prefix}.{k}" if prefix else str(k)
            if key_l in _FORBIDDEN_SECRET_KEYS:
                raise ValueError(
                    f"Secret key {full!r} is forbidden in YAML config; use upload.token_env instead."
                )
            _check_no_secret_keys(v, full)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_secret_keys(item, f"{prefix}[{idx}]")


def _parse_override_value(raw_value: str) -> Any:
    """Safely parse a scalar/bool/null/inline-list override value via yaml.safe_load."""
    return yaml.safe_load(raw_value)


def _apply_override(cfg: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ValueError(f"Invalid --set override {expr!r}; expected key=value.")
    dotted_key, raw_value = expr.split("=", 1)
    dotted_key = dotted_key.strip()
    if not dotted_key:
        raise ValueError(f"Invalid --set override {expr!r}; empty key.")
    value = _parse_override_value(raw_value.strip())

    parts = dotted_key.split(".")
    cur: Any = cfg
    for seg in parts[:-1]:
        m = _PATH_SEGMENT_RE.match(seg)
        if not m:
            raise ValueError(f"Invalid path segment {seg!r} in override {expr!r}.")
        name, idx_str = m.group(1), m.group(2)
        if not isinstance(cur, dict) or name not in cur:
            raise ValueError(f"Unknown key {name!r} in override {expr!r}.")
        cur = cur[name]
        if idx_str is not None:
            idx = int(idx_str)
            if not isinstance(cur, list) or not (0 <= idx < len(cur)):
                raise ValueError(f"List index [{idx}] out of range in override {expr!r}.")
            cur = cur[idx]

    last = parts[-1]
    m_last = _PATH_SEGMENT_RE.match(last)
    if not m_last:
        raise ValueError(f"Invalid path segment {last!r} in override {expr!r}.")
    name, idx_str = m_last.group(1), m_last.group(2)
    if not isinstance(cur, dict):
        raise ValueError(f"Cannot set {name!r} on non-mapping in override {expr!r}.")
    if name not in cur:
        allowed_leaf = _ALLOWED_SECTION_KEYS.get(parts[0], frozenset()) if len(parts) == 2 else frozenset()
        if idx_str is not None or name not in allowed_leaf:
            raise ValueError(f"Unknown key {name!r} in override {expr!r}.")
    if idx_str is not None:
        idx = int(idx_str)
        target_list = cur[name]
        if not isinstance(target_list, list) or not (0 <= idx < len(target_list)):
            raise ValueError(f"List index [{idx}] out of range in override {expr!r}.")
        target_list[idx] = value
    else:
        cur[name] = value


def _require_keys(section_name: str, mapping: Any, required: Sequence[str], allowed: frozenset[str]) -> None:
    if not isinstance(mapping, dict):
        raise ValueError(f"Section {section_name!r} must be a mapping.")
    unknown = set(mapping.keys()) - set(allowed)
    if unknown:
        raise ValueError(
            f"Unknown key(s) in section {section_name!r}: {sorted(unknown)}. "
            f"Allowed: {sorted(allowed)}."
        )
    missing = [k for k in required if k not in mapping]
    if missing:
        raise ValueError(f"Missing required key(s) in section {section_name!r}: {missing}.")


def _require_bool(val: Any, name: str) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {val!r}.")


def _require_int(val: Any, name: str, *, min_val: int | None = None) -> None:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r}.")
    if min_val is not None and val < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")


def _require_num(val: Any, name: str, *, min_val: float | None = None, max_val: float | None = None) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a number, got {val!r}.")
    fval = float(val)
    if min_val is not None and fval < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val}.")
    if max_val is not None and fval > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val}.")


def _validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    _check_no_secret_keys(cfg)

    unknown_top = set(cfg.keys()) - set(REQUIRED_SECTIONS)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level config key(s): {sorted(unknown_top)}. "
            f"Allowed: {sorted(REQUIRED_SECTIONS)}."
        )
    missing_top = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing_top:
        raise ValueError(f"Missing required top-level section(s): {missing_top}.")

    # run
    run = cfg["run"]
    _require_keys("run", run, ("stage", "seed", "output_dir", "target_tokens"), _ALLOWED_SECTION_KEYS["run"])
    if run["stage"] not in VALID_STAGES:
        raise ValueError(f"Invalid run.stage {run['stage']!r}; expected one of {sorted(VALID_STAGES)}.")
    _require_int(run["seed"], "run.seed")
    if not isinstance(run["output_dir"], str) or not run["output_dir"].strip():
        raise ValueError("run.output_dir must be a non-empty string.")
    _require_int(run["target_tokens"], "run.target_tokens", min_val=1)
    if "max_docs" in run and run["max_docs"] is not None:
        _require_int(run["max_docs"], "run.max_docs", min_val=1)
    if "workers" in run and run["workers"] is not None:
        _require_int(run["workers"], "run.workers", min_val=1)
    if "batch_size" in run and run["batch_size"] is not None:
        _require_int(run["batch_size"], "run.batch_size", min_val=1)
    if "log_level" in run and run["log_level"] is not None:
        lvl = str(run["log_level"]).upper()
        if not isinstance(run["log_level"], str) or lvl not in VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid run.log_level {run['log_level']!r}; expected one of {sorted(VALID_LOG_LEVELS)}."
            )
        run["log_level"] = lvl
    if "log_interval_seconds" in run and run["log_interval_seconds"] is not None:
        _require_num(run["log_interval_seconds"], "run.log_interval_seconds")
        if float(run["log_interval_seconds"]) <= 0.0:
            raise ValueError(
                f"run.log_interval_seconds must be > 0, got {run['log_interval_seconds']}."
            )

    # sources
    sources = cfg["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a non-empty list.")
    seen_names: set[str] = set()
    for idx, src in enumerate(sources):
        _require_keys(
            f"sources[{idx}]",
            src,
            ("name", "repo_id", "split", "weight"),
            _ALLOWED_SOURCE_KEYS,
        )
        name = str(src["name"]).strip()
        if not name:
            raise ValueError(f"sources[{idx}].name must be non-empty.")
        if name in seen_names:
            raise ValueError(f"Duplicate source name {name!r}.")
        seen_names.add(name)
        if not isinstance(src["repo_id"], str) or not src["repo_id"].strip():
            raise ValueError(f"sources[{idx}].repo_id must be a non-empty string.")
        if not isinstance(src["split"], str) or not src["split"].strip():
            raise ValueError(f"sources[{idx}].split must be a non-empty string.")
        _require_num(src["weight"], f"sources[{idx}].weight", min_val=0.0)
        if "reverse_files" in src and src["reverse_files"] is not None:
            _require_bool(src["reverse_files"], f"sources[{idx}].reverse_files")
        if "start_file_idx" in src and src["start_file_idx"] is not None:
            _require_int(src["start_file_idx"], f"sources[{idx}].start_file_idx", min_val=0)
        if "end_file_idx" in src and src["end_file_idx"] is not None:
            _require_int(src["end_file_idx"], f"sources[{idx}].end_file_idx", min_val=1)
        if "filters" in src and src["filters"] is not None:
            if not isinstance(src["filters"], list):
                raise ValueError(f"sources[{idx}].filters must be a list of filter mappings.")
            for f_idx, flt in enumerate(src["filters"]):
                _require_keys(
                    f"sources[{idx}].filters[{f_idx}]",
                    flt,
                    ("column", "op", "value"),
                    _ALLOWED_FILTER_KEYS,
                )
                if not isinstance(flt["column"], str) or not flt["column"].strip():
                    raise ValueError(f"sources[{idx}].filters[{f_idx}].column must be a non-empty string.")
                if flt["op"] not in _ALLOWED_FILTER_OPS:
                    raise ValueError(
                        f"Invalid op {flt['op']!r} in sources[{idx}].filters[{f_idx}]; "
                        f"expected one of {sorted(_ALLOWED_FILTER_OPS)}."
                    )
                if "agg" in flt and flt["agg"] is not None and flt["agg"] not in _ALLOWED_FILTER_AGGS:
                    raise ValueError(
                        f"Invalid agg {flt['agg']!r} in sources[{idx}].filters[{f_idx}]; "
                        f"expected one of {sorted(_ALLOWED_FILTER_AGGS)}."
                    )

    is_pretrain_like = run["stage"] in {"tokenizer_sweep", "ablation", "pretrain"}
    if is_pretrain_like:
        weights = [float(s["weight"]) for s in sources]
        total_w = sum(weights)
        if total_w <= 0.0:
            raise ValueError("At least one source must have weight > 0.0.")
        has_disabled = any(w == 0.0 for w in weights)
        if not has_disabled and abs(total_w - 1.0) > 0.01:
            raise ValueError(
                f"Source weights must sum to ~1.0 (got {total_w:.4f}). "
                "Set weight: 0.0 on a source to disable and auto-renormalize."
            )
        if has_disabled and abs(total_w - 1.0) > 1e-6:
            # Auto-renormalize active weights when a source was explicitly disabled with weight: 0.0.
            for s in sources:
                w = float(s["weight"])
                s["weight"] = round(w / total_w, 6) if w > 0.0 else 0.0

    # scrubber
    scr = cfg["scrubber"]
    _require_keys(
        "scrubber",
        scr,
        (
            "unicode_norm",
            "repair_mojibake",
            "strip_html",
            "redact_pii",
            "strip_boilerplate",
            "english_filter",
            "code_filter",
            "min_chars",
            "max_chars",
            "max_dup_line_ratio",
            "max_rep_5gram_ratio",
        ),
        _ALLOWED_SECTION_KEYS["scrubber"],
    )
    if scr["unicode_norm"] not in VALID_UNICODE_NORMS:
        raise ValueError(f"Invalid scrubber.unicode_norm {scr['unicode_norm']!r}.")
    if scr["repair_mojibake"] not in VALID_MOJIBAKE_MODES:
        raise ValueError(f"Invalid scrubber.repair_mojibake {scr['repair_mojibake']!r}.")
    for bkey in ("strip_html", "redact_pii", "strip_boilerplate", "english_filter", "code_filter"):
        _require_bool(scr[bkey], f"scrubber.{bkey}")
    if "drop_overlong" in scr:
        _require_bool(scr["drop_overlong"], "scrubber.drop_overlong")
    _require_int(scr["min_chars"], "scrubber.min_chars", min_val=0)
    _require_int(scr["max_chars"], "scrubber.max_chars", min_val=1)
    _require_num(scr["max_dup_line_ratio"], "scrubber.max_dup_line_ratio", min_val=0.0, max_val=1.0)
    _require_num(scr["max_rep_5gram_ratio"], "scrubber.max_rep_5gram_ratio", min_val=0.0, max_val=1.0)
    if "min_english_score" in scr:
        _require_num(scr["min_english_score"], "scrubber.min_english_score", min_val=0.0, max_val=1.0)

    # dedup
    dedup = cfg["dedup"]
    _require_keys(
        "dedup",
        dedup,
        ("exact_hash", "minhash", "decontam_13gram", "eval_jsonl"),
        _ALLOWED_SECTION_KEYS["dedup"],
    )
    for bkey in ("exact_hash", "minhash", "decontam_13gram"):
        _require_bool(dedup[bkey], f"dedup.{bkey}")
    if dedup["eval_jsonl"] is not None and not isinstance(dedup["eval_jsonl"], str):
        raise ValueError("dedup.eval_jsonl must be a string path or null.")
    if "minhash_threshold" in dedup:
        _require_num(dedup["minhash_threshold"], "dedup.minhash_threshold", min_val=0.0, max_val=1.0)
    if "minhash_max_docs" in dedup:
        _require_int(dedup["minhash_max_docs"], "dedup.minhash_max_docs", min_val=1)

    # tokenizer
    tok = cfg["tokenizer"]
    _require_keys(
        "tokenizer",
        tok,
        ("variants", "vocab_size", "stage1_ratio", "train_docs", "min_frequency"),
        _ALLOWED_SECTION_KEYS["tokenizer"],
    )
    variants = tok["variants"]
    if not isinstance(variants, list) or not variants:
        raise ValueError("tokenizer.variants must be a non-empty list.")
    for v in variants:
        if not isinstance(v, str) or not _VARIANT_RE.match(v):
            raise ValueError(
                f"Invalid tokenizer variant {v!r}; expected 'bpe', 'superbpe', or 'superbpe_0.XX'."
            )
    _require_int(tok["vocab_size"], "tokenizer.vocab_size", min_val=512)
    if tok["vocab_size"] % 128 != 0:
        raise ValueError(f"tokenizer.vocab_size must be a multiple of 128, got {tok['vocab_size']}.")
    _require_num(tok["stage1_ratio"], "tokenizer.stage1_ratio")
    if not (0.0 < float(tok["stage1_ratio"]) < 1.0):
        raise ValueError(
            f"tokenizer.stage1_ratio must be strictly between 0.0 and 1.0, got {tok['stage1_ratio']}."
        )
    _require_int(tok["train_docs"], "tokenizer.train_docs", min_val=1)
    _require_int(tok["min_frequency"], "tokenizer.min_frequency", min_val=1)
    if "load_from" in tok and tok["load_from"] is not None:
        if not isinstance(tok["load_from"], str) or not tok["load_from"].strip():
            raise ValueError("tokenizer.load_from must be a non-empty path string or null.")
    if "version" in tok and tok["version"] is not None:
        if tok["version"] not in {"v1", "v2"}:
            raise ValueError(f"Invalid tokenizer.version {tok['version']!r}; expected 'v1' or 'v2'.")

    # validation
    val = cfg["validation"]
    _require_keys("validation", val, ("max_docs", "target_bytes"), _ALLOWED_SECTION_KEYS["validation"])
    _require_int(val["max_docs"], "validation.max_docs", min_val=1)
    _require_int(val["target_bytes"], "validation.target_bytes", min_val=1)

    # packing
    pack = cfg["packing"]
    _require_keys(
        "packing",
        pack,
        ("dtype", "shard_tokens", "compress_zstd", "flush_every_shards", "flush_interval_seconds"),
        _ALLOWED_SECTION_KEYS["packing"],
    )
    if pack["dtype"] not in VALID_DTYPES:
        raise ValueError(f"Invalid packing.dtype {pack['dtype']!r}; expected 'uint16' or 'uint32'.")
    _require_int(pack["shard_tokens"], "packing.shard_tokens", min_val=1)
    _require_bool(pack["compress_zstd"], "packing.compress_zstd")
    _require_int(pack["flush_every_shards"], "packing.flush_every_shards", min_val=1)
    _require_num(pack["flush_interval_seconds"], "packing.flush_interval_seconds", min_val=0.0)
    if "zstd_level" in pack:
        _require_int(pack["zstd_level"], "packing.zstd_level", min_val=1)

    # upload
    up = cfg["upload"]
    _require_keys(
        "upload",
        up,
        ("hf_repo", "path_prefix", "private", "token_env"),
        _ALLOWED_SECTION_KEYS["upload"],
    )
    if up["hf_repo"] is not None and not isinstance(up["hf_repo"], str):
        raise ValueError("upload.hf_repo must be a string or null.")
    if not isinstance(up["path_prefix"], str) or not up["path_prefix"].strip():
        raise ValueError("upload.path_prefix must be a non-empty string.")
    _require_bool(up["private"], "upload.private")
    if not isinstance(up["token_env"], str) or not up["token_env"].strip():
        raise ValueError("upload.token_env must be a non-empty env var name.")

    return cfg


def load_nano_config(
    config_path: str | Path,
    overrides: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Load, apply ``--set`` overrides, and strictly validate a nano YAML config."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a top-level YAML mapping.")
    cfg = copy.deepcopy(raw)
    for expr in overrides or ():
        _apply_override(cfg, expr)
    return _validate_config(cfg)


def save_resolved_config(cfg: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Persist secret-free resolved config to ``<output_dir>/run_config.resolved.yaml``."""
    _check_no_secret_keys(cfg)
    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "run_config.resolved.yaml"
    out_path.write_text(
        yaml.safe_dump(dict(cfg), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out_path


__all__ = [
    "REQUIRED_SECTIONS",
    "VALID_STAGES",
    "load_nano_config",
    "save_resolved_config",
]
