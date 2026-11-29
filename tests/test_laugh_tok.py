from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer
import yaml

import laugh_tok
from scripts.pack_ablation_pair import run_ablation_pack
import smol_stream_pack as sp


STRICT_MANIFEST_KEYS = {
    "schema_version",
    "manifest_type",
    "shard_id",
    "data_path",
    "compatibility_profile",
    "header_bytes",
    "token_dtype",
    "byte_order",
    "token_count",
    "token_id_min",
    "token_id_max",
    "vocab_size",
    "file_size_bytes",
    "sha256",
    "documents",
}


def _build_training_corpus(path: Path) -> None:
    lines = []
    for i in range(250):
        lines.append(
            f"def compute_{i % 7}(alpha, beta):\n"
            "    if alpha == 2026 and beta != 1999:\n"
            "        return (alpha // 3) + (beta ** 2)\n"
            "        nested_val = alpha <= beta and alpha >= 0\n"
            "\tx = alpha -> beta\n\n"
        )
        lines.append(
            f"Theorem {i % 5}: Given x := 2026, y += 1, z -= 2, w *= 3, q /= 4, "
            "a << 2, b >> 1, c && d || e => true.\n"
        )
        lines.append(
            "The quick brown fox jumps over the lazy dog with mathematical rigor "
            "and algorithmic clarity across epochs.\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def test_reserved_ids_digit_isolation_and_operators(tmp_path: Path) -> None:
    corpus = tmp_path / "train.txt"
    _build_training_corpus(corpus)

    tok = laugh_tok.train_from_files([str(corpus)], vocab_size=512, min_frequency=2)
    assert tok.eos_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.pad_token_id == 2
    assert tok.unk_token_id == 3

    expected_specials = {
        "<|endoftext|>": 0,
        "<|bos|>": 1,
        "<|pad|>": 2,
        "<|unk|>": 3,
        "<|think|>": 4,
        "<|/think|>": 5,
        "<|code|>": 6,
        "<|/code|>": 7,
        "<|user|>": 8,
        "<|assistant|>": 9,
        "<|system|>": 10,
        "<|reserved_11|>": 11,
        "<|reserved_12|>": 12,
        "<|reserved_13|>": 13,
        "<|reserved_14|>": 14,
        "<|reserved_15|>": 15,
    }
    assert tok.special_tokens == expected_specials
    for s, idx in expected_specials.items():
        assert tok.encode(s, add_bos=False, add_eos=False) == [idx]

    # Single-digit isolation: "2026" must always produce 4 tokens matching individual digits
    digits_2026 = tok.encode("2026")
    assert len(digits_2026) == 4
    assert digits_2026 == [
        16 + ord("2"),
        16 + ord("0"),
        16 + ord("2"),
        16 + ord("6"),
    ]

    # Indentation runs stay intact as single tokens when learned (>= min_frequency=2)
    ids_4 = tok.encode("    return")
    assert tok.decode([ids_4[0]]) == "    "
    ids_8 = tok.encode("        nested")
    assert tok.decode([ids_8[0]]) == "        "

    # Operators stay atomic even when preceded by a single space
    for op in ("==", "!=", "<=", ">=", "->", "=>", ":=", "**", "//", "+=", "-=", "*=", "/=", "<<", ">>", "&&", "||"):
        encoded = tok.encode(f"a {op} b")
        decoded_tokens = [tok.decode([tid]) for tid in encoded]
        assert any(op in piece for piece in decoded_tokens), f"Operator {op} split: {decoded_tokens}"

    # Byte fallback: unseen unicode emits zero <unk> and round-trips losslessly
    exotic = "🚀 日本語 café naïve ∑ ∫ ∞ \u00e9"
    exotic_ids = tok.encode(exotic)
    assert 3 not in exotic_ids
    assert all(0 <= tid < tok.vocab_size for tid in exotic_ids)
    assert tok.decode(exotic_ids) == exotic


def test_hf_tokenizer_json_bit_exact_parity_and_u16_bytes(tmp_path: Path) -> None:
    corpus = tmp_path / "train.txt"
    _build_training_corpus(corpus)

    tok = laugh_tok.train_from_files([str(corpus)], vocab_size=640, min_frequency=2)
    hf_dir = tmp_path / "tokenizer"
    tok.save_hf_tokenizer(str(hf_dir))

    assert tok.cached_pretokens > 0
    assert (hf_dir / "tokenizer.json").is_file()
    assert (hf_dir / "tokenizer_config.json").is_file()
    assert (hf_dir / "special_tokens_map.json").is_file()

    raw_tok_json = json.loads((hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = raw_tok_json["added_tokens"]
    assert len(added) == 16
    for idx, entry in enumerate(added):
        assert entry["id"] == idx
        assert entry["special"] is True
        assert entry["normalized"] is False
        assert entry["lstrip"] is False
        assert entry["rstrip"] is False
        assert entry["single_word"] is False

    tk_tok = Tokenizer.from_file(str(hf_dir / "tokenizer.json"))
    hf_tok = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True)
    reloaded = laugh_tok.LaughTokenizer.from_hf_tokenizer(str(hf_dir))

    assert hf_tok.eos_token_id == 0
    assert hf_tok.bos_token_id == 1
    assert hf_tok.pad_token_id == 2
    assert hf_tok.unk_token_id == 3
    assert len(hf_tok) == tok.vocab_size

    samples = [
        "    if alpha == 2026 and beta != 1999:\n        return alpha // 3\n\n",
        "        indented_8 = x ** 2 + y -> z\n\treturn x := 1",
        "<|bos|><|think|>12345 + 67890 == 80235<|/think|><|code|>x <<= 1<|/code|><|endoftext|>",
        "<|user|>Solve: a <= b && c || d<|assistant|>Result: 42 🚀 日本語",
        "line1\r\n    line2\r\n",
        "x = 1   \ndef f():\n",
        "def f( x , y ):\n    return [ 1 , 2 ]",
        "<|think<|not_special|><|bos|><|think|>2026<|/think|><|endoftext|>",
        "prefix <|think|> mid <|/think|> <|code|>x = 1<|/code|> suffix",
    ]
    for s in samples:
        rust_ids = tok.encode(s, add_bos=False, add_eos=False)
        reloaded_ids = reloaded.encode(s, add_bos=False, add_eos=False)
        tk_ids = tk_tok.encode(s).ids
        hf_ids = hf_tok.encode(s, add_special_tokens=False)
        assert rust_ids == reloaded_ids
        assert rust_ids == tk_ids, f"tokenizers mismatch on {s!r}"
        assert rust_ids == hf_ids, f"AutoTokenizer mismatch on {s!r}"
        assert tok.decode(rust_ids, skip_special_tokens=False) == s
        assert hf_tok.decode(hf_ids, skip_special_tokens=False) == s

    # Verify batch + little-endian uint16 bytes output (with larger multi-chunk batch exercising par_chunks)
    large_batch = samples * 20
    batch_ids = tok.encode_batch(large_batch, add_bos=False, add_eos=True)
    raw_u16 = tok.encode_to_u16_bytes(large_batch, add_bos=False, add_eos=True)
    arr = np.frombuffer(raw_u16, dtype="<u2")
    flat_expected = [tid for seq in batch_ids for tid in seq]
    assert arr.tolist() == flat_expected
    assert all(seq[-1] == 0 for seq in batch_ids)


def test_ablation_config_and_dual_tokenizer_packing(tmp_path: Path) -> None:
    cfg = yaml.safe_load(Path("configs/smol/ablation_tiny_reasoning.yaml").read_text(encoding="utf-8"))
    sources = cfg["sources"]
    weights = {s["name"]: s["weight"] for s in sources}
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert weights == {
        "fineweb_edu": 0.30,
        "cosmopedia_v2": 0.20,
        "starcoder_python": 0.30,
        "finemath": 0.20,
    }

    # Build a synthetic multi-doc local JSONL corpus (>= 150 unique docs)
    corpus_jsonl = tmp_path / "corpus.jsonl"
    docs = []
    for i in range(180):
        docs.append(
            json.dumps(
                {
                    "text": (
                        f"Document #{i}:    def fn_{i}(x):\n"
                        f"        if x == {2000 + i} and x != 999:\n"
                        f"            return x // 2 + {i}\n"
                        f"Math reasoning note {i}: a ** 2 + b ** 2 == c ** 2.\n"
                    )
                    * 4
                }
            )
            + "\n"
        )
    corpus_jsonl.write_text("".join(docs), encoding="utf-8")

    # Prepare a local fast tokenizer to act as offline baseline "smollm2-49k" stand-in
    baseline_src = tmp_path / "baseline_src.txt"
    _build_training_corpus(baseline_src)
    base_tok = laugh_tok.train_from_files([str(baseline_src)], vocab_size=400, min_frequency=2)
    base_tok_dir = tmp_path / "baseline_49k_tok"
    base_tok.save_hf_tokenizer(str(base_tok_dir))

    out_dir = tmp_path / "ablation_out"
    summary = run_ablation_pack(
        config_path=Path("configs/smol/ablation_tiny_reasoning.yaml"),
        output_dir=out_dir,
        local_corpus=corpus_jsonl,
        smollm2_tokenizer_override=str(base_tok_dir),
        tokenizer_train_bytes=20_000,
        eval_bytes=8_000,
        train_target_tokens=6_000,
        shard_size_tokens=3_500,
    )

    assert (out_dir / "tokenizer" / "tokenizer.json").is_file()
    assert (out_dir / "tokenizer" / "tokenizer_config.json").is_file()
    assert (out_dir / "tokenizer" / "special_tokens_map.json").is_file()

    # Check eval_manifest.json & heldout_val.txt
    eval_dir = out_dir / "eval"
    eval_txt = eval_dir / "heldout_val.txt"
    eval_8k = eval_dir / "heldout_val_8k.bin"
    eval_49k = eval_dir / "heldout_val_49k.bin"
    eval_manifest = json.loads((eval_dir / "eval_manifest.json").read_text(encoding="utf-8"))

    assert eval_manifest["text_file"] == "heldout_val.txt"
    assert eval_manifest["utf8_bytes"] == eval_txt.stat().st_size
    assert eval_manifest["shards"]["laugh-tok-8k"]["file"] == "heldout_val_8k.bin"
    assert eval_manifest["shards"]["laugh-tok-8k"]["token_count"] == eval_8k.stat().st_size // 2
    assert eval_manifest["shards"]["laugh-tok-8k"]["eos_token_id"] == 0
    assert eval_manifest["shards"]["smollm2-49k"]["file"] == "heldout_val_49k.bin"
    assert eval_manifest["shards"]["smollm2-49k"]["token_count"] == eval_49k.stat().st_size // 2
    assert eval_manifest["shards"]["smollm2-49k"]["eos_token_id"] == 0

    # Check paired training shards & strict explicit_v1 manifest schema (no extra keys)
    manifests_8k = sorted((out_dir / "stage1_8k").glob("*.manifest.json"))
    manifests_49k = sorted((out_dir / "stage1_49k").glob("*.manifest.json"))
    assert len(manifests_8k) >= 1
    assert len(manifests_8k) == len(manifests_49k)

    eos_count_8k = 0
    eos_count_49k = 0
    total_8k = 0
    packed_8k_doc_hashes: set[str] = set()
    trained_8k = laugh_tok.LaughTokenizer.from_hf_tokenizer(str(out_dir / "tokenizer"))

    for m8_path, m49_path in zip(manifests_8k, manifests_49k):
        m8 = json.loads(m8_path.read_text(encoding="utf-8"))
        m49 = json.loads(m49_path.read_text(encoding="utf-8"))
        assert set(m8.keys()) == STRICT_MANIFEST_KEYS
        assert set(m49.keys()) == STRICT_MANIFEST_KEYS
        assert m8["header_bytes"] == 0 and m49["header_bytes"] == 0
        assert m8["token_dtype"] == "uint16" and m49["token_dtype"] == "uint16"
        assert m8["byte_order"] == "little" and m49["byte_order"] == "little"
        assert m8["documents"] == {"storage": "unavailable"}

        b8_path = out_dir / "stage1_8k" / m8["data_path"]
        b49_path = out_dir / "stage1_49k" / m49["data_path"]
        assert hashlib.sha256(b8_path.read_bytes()).hexdigest() == m8["sha256"]
        assert hashlib.sha256(b49_path.read_bytes()).hexdigest() == m49["sha256"]

        arr8 = np.frombuffer(b8_path.read_bytes(), dtype="<u2")
        arr49 = np.frombuffer(b49_path.read_bytes(), dtype="<u2")
        assert int(arr8.size) == m8["token_count"]
        assert int(arr49.size) == m49["token_count"]
        assert int(arr8.max()) < m8["vocab_size"]
        assert int(arr49.max()) < m49["vocab_size"]
        total_8k += int(arr8.size)
        eos_count_8k += int((arr8 == 0).sum())
        eos_count_49k += int((arr49 == 0).sum())

        # Reconstruct docs separated by eos=0 and confirm disjointness from heldout_val.txt
        cur: list[int] = []
        for tid in arr8.tolist():
            if tid == 0:
                if cur:
                    packed_8k_doc_hashes.add(trained_8k.decode(cur))
                    cur.clear()
            else:
                cur.append(tid)

    # Same underlying documents packed in both 8k and 49k
    assert eos_count_8k == eos_count_49k
    assert summary["train_tokens_8k"] == total_8k

    # Zero overlap between eval heldout_val.txt and training documents
    eval_text = eval_txt.read_text(encoding="utf-8")
    for doc_str in packed_8k_doc_hashes:
        assert doc_str.strip() not in eval_text

    # Confirm smol_stream_pack.py can also load the exported HF tokenizer directly
    hf_fast = AutoTokenizer.from_pretrained(str(out_dir / "tokenizer"), use_fast=True)
    toks_u16, lens_i32, stats = sp.tokenize_and_filter_rows(
        [{"text": "def f(x):\n    return x + 2026\n"}],
        {"name": "code", "filters": {"min_words": 2}},
        hf_fast,
        eos_id=0,
        vocab_size=summary["vocab_size_8k"],
    )
    assert stats["accepted"] == 1
    assert toks_u16[-1] == 0 and int(lens_i32[0]) == toks_u16.size


def test_iter_hf_weighted_docs_with_ablation_config(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts.pack_ablation_pair import _iter_hf_weighted_docs

    cfg = yaml.safe_load(Path("configs/smol/ablation_tiny_reasoning.yaml").read_text(encoding="utf-8"))

    rows_by_source = {
        "fineweb_edu": [
            {
                "text": f"FineWeb sample {i}: " + ("lecture on linear algebra and singular value decomposition. " * 120),
                "id": f"fw-{i}",
                "url": f"https://edu.example/{i}",
                "language": "en",
                "language_score": 0.99,
                "token_count": 1200,
                "score": 4.5,
                "int_score": 4,
                "dataset": "fineweb-edu",
            }
            for i in range(2)
        ],
        "cosmopedia_v2": [
            {
                "text": f"Cosmopedia sample {i}: " + ("synthetic textbook chapter explaining dynamic programming and graphs. " * 120),
                "token_length": 1100,
                "seed_data": "openstax",
            }
            for i in range(2)
        ],
        "starcoder_python": [
            {
                "content": f"# starcoder sample {i}\n" + ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    return arr\n\n") * 20,
                "id": f"sc-{i}",
                "max_stars_repo_name": "org/algo",
            }
            for i in range(2)
        ],
        "finemath": [
            {
                "text": f"FineMath sample {i}: " + ("proof of the Cauchy-Schwarz inequality over real inner product spaces. " * 120),
                "url": f"https://math.example/{i}",
                "language": "en",
                "language_score": 0.99,
                "token_count": 900,
                "score": 4.8,
                "int_score": 5,
            }
            for i in range(2)
        ],
    }

    expected_docs: list[str] = []
    for src in cfg["sources"]:
        name = src["name"]
        rows = rows_by_source[name]
        for row in rows:
            expected_docs.append(row.get("text") or row["content"])
        pq_path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), pq_path)
        src["local_files"] = [str(pq_path)]

    class DummyHF:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(huggingface_hub, "HfApi", DummyHF)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", DummyHF)

    yielded = list(_iter_hf_weighted_docs(cfg, seed=42, prefetch_dir=tmp_path / "prefetch"))
    assert len(yielded) == len(expected_docs) == 8
    assert sorted(yielded) == sorted(expected_docs)


def test_pack_ablation_runtime_guards_and_live_logging(tmp_path: Path, capsys) -> None:
    import logging
    import os
    import subprocess
    import sys

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "TORCH_DEVICE_BACKEND_AUTOLOAD",
            "PJRT_DEVICE",
            "TPU_SKIP_MDS_QUERY",
            "TOKENIZERS_PARALLELISM",
            "HF_XET_HIGH_PERFORMANCE",
        }
    }
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import logging, os, scripts.pack_ablation_pair as p; "
                "assert os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] == '0'; "
                "assert os.environ['PJRT_DEVICE'] == 'CPU'; "
                "assert os.environ['TPU_SKIP_MDS_QUERY'] == '1'; "
                "assert os.environ['TOKENIZERS_PARALLELISM'] == 'true'; "
                "assert os.environ['HF_XET_HIGH_PERFORMANCE'] == '1'; "
                "assert logging.getLogger('httpx').level >= logging.WARNING; "
                "assert logging.getLogger('huggingface_hub').level >= logging.WARNING; "
                "print('GUARDS_OK')"
            ),
        ],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "GUARDS_OK" in probe.stdout

    corpus_jsonl = tmp_path / "corpus.jsonl"
    rows = [
        {
            "text": (
                f"Doc {i}:    def f_{i}(x):\n"
                f"        return x + {2000 + i}\n"
            )
            * 4
        }
        for i in range(120)
    ]
    corpus_jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    tok_src = tmp_path / "tok_src.txt"
    _build_training_corpus(tok_src)
    base_tok = laugh_tok.train_from_files([str(tok_src)], vocab_size=400, min_frequency=2)
    base_dir = tmp_path / "base_tok"
    base_tok.save_hf_tokenizer(str(base_dir))

    capsys.readouterr()
    run_ablation_pack(
        config_path=Path("configs/smol/ablation_tiny_reasoning.yaml"),
        output_dir=tmp_path / "out",
        local_corpus=corpus_jsonl,
        smollm2_tokenizer_override=str(base_dir),
        tokenizer_train_bytes=12_000,
        eval_bytes=5_000,
        train_target_tokens=3_000,
        shard_size_tokens=2_000,
        log_interval_seconds=0.0,
    )
    captured = capsys.readouterr().out
    assert "[ablation] config=" in captured
    assert "[tokenizer] Ready vocab_size=" in captured
    assert "[eval] utf8_bytes=" in captured
    assert "[shard 00000]" in captured
    assert "[train] " in captured and "ktok/s" in captured


