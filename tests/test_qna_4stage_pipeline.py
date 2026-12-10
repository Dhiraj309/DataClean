from __future__ import annotations

from array import array
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pytest

import qna_prepare_data as qna
from qna_scrubber import (
    DEFAULT_EVAL_BENCHMARK_PATH,
    SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST,
    build_eval_13gram_index,
    clean_and_filter_document,
    deduplicate_and_decontaminate_preferences,
    deduplicate_and_decontaminate_sft,
    duplicate_line_ratio,
    english_heuristic_score,
    filter_smoltalk2_mid_conversation,
    filter_smoltalk2_sft_trajectory,
    has_ngram_overlap,
    is_allowed_smoltalk2_split,
    passes_code_quality_filter,
    passes_python_syntax_filter,
    repeated_ngram_ratio,
    strip_web_boilerplate,
)
from qna_shard_writer import (
    compress_file_zstd,
    decompress_file_zstd,
    load_pack_cursor,
    pack_token_documents_to_shards,
    upload_and_prune_shard_batch,
    write_packed_binary_shard,
)
from smol_pipeline import accepts, normalize_row


class MockQnATokenizer:
    """Deterministic minimal Q&A tokenizer with all 13 required special tokens."""

    def __init__(self) -> None:
        specials = [
            "<|pad|>",
            "<|bos|>",
            "<|eos|>",
            "<|unk|>",
            "<|user|>",
            "<|assistant|>",
            "<|search|>",
            "</|search|>",
            "<|python|>",
            "</|python|>",
            "<|tool_out|>",
            "</|tool_out|>",
            "<|end|>",
        ]
        self._vocab: dict[str, int] = {tok: i for i, tok in enumerate(specials)}
        for b in range(256):
            self._vocab[f"<byte_{b}>"] = len(specials) + b
        self.eos_token_id = self._vocab["<|eos|>"]
        self.pad_token_id = self._vocab["<|pad|>"]

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._vocab:
            return [self._vocab[text]]
        # Encode whitespace-delimited tokens deterministically into [13..268]
        out: list[int] = []
        for word in text.split():
            h = sum(ord(ch) for ch in word) % 256
            out.append(13 + h)
        return out


def test_stage1_21b_and_stage2_4b_mix_weights_and_auth_guards() -> None:
    s1 = qna.build_stage1_21b_sources()
    assert abs(sum(s.weight for s in s1) - 1.0) < 1e-9
    by_repo_s1 = {}
    for s in s1:
        by_repo_s1[s.repo_id] = by_repo_s1.get(s.repo_id, 0.0) + s.weight
    assert pytest.approx(by_repo_s1[qna.FINEPDFS_DCLM_FINEWEB_REPO]) == 0.65
    assert pytest.approx(by_repo_s1[qna.FINEPHRASE_REPO]) == 0.15
    assert pytest.approx(by_repo_s1[qna.STARCODERDATA_REPO]) == 0.12
    assert pytest.approx(by_repo_s1[qna.FINEMATH_REPO]) == 0.08

    s2 = qna.build_stage2_4b_sources()
    assert abs(sum(s.weight for s in s2) - 1.0) < 1e-9
    s2_swallow = qna.build_stage2_4b_sources(
        math_source="swallow_math_v2",
        code_source="swallow_code_v2",
    )
    assert any(s.repo_id == qna.SWALLOW_MATH_V2_REPO for s in s2_swallow)
    assert any(s.repo_id == qna.SWALLOW_CODE_V2_REPO for s in s2_swallow)

    # Gated repo auth error raises PermissionError with actionable message
    def gated_loader(repo_id, *args, **kwargs):
        raise RuntimeError("401 Client Error: Cannot access gated repo bigcode/starcoderdata")

    with pytest.raises(PermissionError, match="bigcode/starcoderdata"):
        qna._open_streaming_dataset(s1[2], loader_fn=gated_loader)

    # Missing text/content columns raises ValueError cleanly
    bad_spec = qna.CorpusSourceSpec(repo_id="dummy/bad", weight=1.0, text_columns=("text", "content"))
    with pytest.raises(ValueError, match="contain none of expected columns"):
        list(
            qna.stream_weighted_corpus(
                [bad_spec],
                max_total_documents=5,
                loader_fn=lambda *a, **k: [{"blob_id": f"b{i}"} for i in range(12)],
            )
        )


def test_quality_scrubbers_repetition_boilerplate_english_and_python_syntax() -> None:
    # Boilerplate + short length hygiene
    noisy_short = "Accept all cookies\nEnable JavaScript\nAll rights reserved.\nHi."
    assert strip_web_boilerplate(noisy_short) == "Hi."
    assert clean_and_filter_document(noisy_short) is None

    # Duplicate line ratio > 50%
    dup_lines = "\n".join(["Repeated boilerplate sentence about system logs."] * 6 + ["Unique closing line."])
    assert duplicate_line_ratio(dup_lines) > 0.50
    assert clean_and_filter_document(dup_lines, min_chars=50) is None

    # Repeated 5-gram ratio > 30%
    rep_5gram = " ".join(["the quick brown fox jumped over the fence"] * 8)
    assert repeated_ngram_ratio(rep_5gram, n=5) > 0.30
    assert clean_and_filter_document(rep_5gram, min_chars=50) is None

    # Non-English rejection (< 0.80 heuristic) vs clean English acceptance
    spanish = (
        "Los modelos de lenguaje grandes utilizan mecanismos de atención para procesar "
        "secuencias de texto con mucha precisión y rendimiento en múltiples tareas."
    ) * 3
    assert english_heuristic_score(spanish) < 0.80
    assert clean_and_filter_document(spanish) is None

    english = (
        "Transformers process packed sequences efficiently when document boundaries are masked "
        "using uint64 offset sidecars and rotary positional embeddings across layers. "
        "Careful learning rate schedules and clean validation splits allow tiny models to "
        "generalize cleanly without overfitting noisy web boilerplate."
    )
    assert english_heuristic_score(english) >= 0.80
    assert clean_and_filter_document(english) is not None

    # Python & Code hygiene
    minified = "x=" + ("1+" * 300) + "1"
    assert not passes_code_quality_filter(minified, max_line_len=500)
    assert clean_and_filter_document(minified, is_code=True, is_python=True) is None

    broken_py = "def broken(a, b):\n    if a == b\n        return a + b\n" * 3
    assert not passes_python_syntax_filter(broken_py)
    assert clean_and_filter_document(broken_py, is_code=True, is_python=True, min_code_chars=20) is None

    valid_py = (
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def multiply(x: float, y: float) -> float:\n"
        "    result = x * y\n"
        "    return result\n"
    )
    assert passes_python_syntax_filter(valid_py)
    assert clean_and_filter_document(valid_py, is_code=True, is_python=True, min_code_chars=20) is not None

    # Verify smol_pipeline.accepts() exposes opt-in scrubber keys cleanly
    cfg_norm = {"source": {"repo_id": "dummy/py"}}
    row_bad = normalize_row({"text": broken_py}, cfg_norm, "starcoder_python")
    ok_bad, reason_bad = accepts(row_bad, {"check_python_syntax": True})
    assert not ok_bad and reason_bad == "python_syntax"
    row_ok = normalize_row({"text": valid_py}, cfg_norm, "starcoder_python")
    ok_good, _ = accepts(row_ok, {"check_python_syntax": True, "max_dup_line_ratio": 0.50})
    assert ok_good


def test_smoltalk2_mid_3800_and_sft_english_no_think_allowlist() -> None:
    tok = MockQnATokenizer()
    # Stage 2 Mid <= 3,800 token filter
    short_turns = [
        {"role": "user", "content": "Explain why TCP uses sequence numbers."},
        {"role": "assistant", "content": "TCP assigns byte sequence numbers so receivers reorder packets reliably."},
    ]
    short_fmt = qna.format_stage2_conversation(short_turns)
    assert filter_smoltalk2_mid_conversation(short_turns, formatted_text=short_fmt, tokenizer=tok, max_tokens=3800)

    long_turns = [
        {"role": "user", "content": "Solve a hard olympiad proof."},
        {"role": "assistant", "content": "<think>" + ("reasoning step alpha beta gamma " * 1000) + "</think>Answer: 42."},
    ]
    long_fmt = qna.format_stage2_conversation(long_turns)
    assert not filter_smoltalk2_mid_conversation(long_turns, formatted_text=long_fmt, tokenizer=tok, max_tokens=3800)

    # Stage 3 SFT allowlist blocks multilingual & _think splits
    assert not is_allowed_smoltalk2_split("SFT", "smoltalk_multilingual_8languages_lang_5_no_think")
    assert not is_allowed_smoltalk2_split("SFT", "LongAlign_64k_Qwen3_32B_yarn_131k_think")
    assert not is_allowed_smoltalk2_split("SFT", "OpenThoughts3_1.2M_think")
    assert is_allowed_smoltalk2_split("SFT", SMOLTALK2_SFT_ENGLISH_NO_THINK_ALLOWLIST[0])
    assert not is_allowed_smoltalk2_split("Preference", "tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think")
    assert is_allowed_smoltalk2_split("Preference", "llama_3.1_tulu_3_8b_preference_mixture_no_think")

    with pytest.raises(ValueError, match="English-only _no_think policy"):
        list(qna._open_smoltalk2_rows("SFT", split="smoltalk_multilingual_8languages_lang_5_no_think"))

    # filter_smoltalk2_sft_trajectory rejects non-English, <think>, and >4096 tokens
    assert filter_smoltalk2_sft_trajectory(
        [
            {"role": "user", "content": "¿Cuál es la capital de Francia en el mapa europeo?"},
            {"role": "assistant", "content": "La capital de Francia es París, situada en el norte del país."},
        ],
        tokenizer=tok,
    ) is None
    assert filter_smoltalk2_sft_trajectory(
        [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "<think>Add two and two to obtain four.</think>4"},
        ],
        tokenizer=tok,
    ) is None
    assert filter_smoltalk2_sft_trajectory(short_turns, tokenizer=tok, max_tokens=4096) is not None


def test_13gram_substring_decontamination_and_prompt_dedup() -> None:
    assert DEFAULT_EVAL_BENCHMARK_PATH.is_file()
    grams, exact_prompts = build_eval_13gram_index(DEFAULT_EVAL_BENCHMARK_PATH)
    assert len(exact_prompts) >= 90

    # qna_001 prompt in benchmarks/qna_eval_100.json
    contaminated_sub = "Random prefix text before Which city serves as the capital of Australia? and trailing text."
    assert has_ngram_overlap(contaminated_sub, grams, exact_prompts=exact_prompts)

    # 13-gram overlap from mock_search_results snippet in qna_001
    snippet_13gram = (
        "Canberra is the federal capital city of Australia selected in 1908 as a compromise between Sydney and Melbourne"
    )
    assert has_ngram_overlap(snippet_13gram, grams, exact_prompts=exact_prompts)

    clean_sft = [
        [
            {"role": "user", "content": "Which city serves as the capital of Australia?"},
            {"role": "assistant", "content": "Canberra."},
        ],
        [
            {"role": "user", "content": "Explain RMSNorm stability in deep networks."},
            {"role": "assistant", "content": "RMSNorm rescales activations by root mean square."},
        ],
        [
            {"role": "user", "content": "explain   rmsnorm stability in deep networks!"},
            {"role": "assistant", "content": "Duplicate prompt variation."},
        ],
    ]
    kept_sft = list(deduplicate_and_decontaminate_sft(clean_sft, eval_path=DEFAULT_EVAL_BENCHMARK_PATH))
    assert len(kept_sft) == 1
    assert "RMSNorm" in kept_sft[0][0]["content"]

    prefs = [
        {"prompt": "Which city serves as the capital of Australia?", "chosen": "Canberra", "rejected": "Sydney"},
        {"prompt": "Compute 46 * 23.", "chosen": "1058", "rejected": "1048"},
        {"prompt": "Compute 46 * 23!", "chosen": "1058", "rejected": "999"},
    ]
    kept_prefs = deduplicate_and_decontaminate_preferences(prefs, eval_path=DEFAULT_EVAL_BENCHMARK_PATH)
    assert len(kept_prefs) == 1
    assert kept_prefs[0]["chosen"] == "1058"


def test_resumable_cursor_skip_zstd_hfxet_and_sidecars(tmp_path: Path, monkeypatch) -> None:
    tok = MockQnATokenizer()
    raw_rows = [
        {"text": f"Unique clean English document number {i} discussing transformer scaling laws and rotary embeddings."}
        for i in range(12)
    ]

    spec = qna.CorpusSourceSpec(repo_id="dummy/stage1", weight=1.0, text_columns=("text",))
    cursor_path = tmp_path / "cursor.json"
    out_dir = tmp_path / "shards"

    # Run 1: stream docs 0..5, flush after shard 0
    docs_run1 = []
    progress1 = {"seen": 0, "raw": 0, "c_seen": 0, "c_raw": 0}

    def track1(it):
        for x in it:
            progress1["c_seen"] = progress1["seen"]
            progress1["c_raw"] = progress1["raw"]
            yield x

    stream1 = track1(
        qna.stream_weighted_corpus(
            [spec],
            max_total_documents=6,
            seed=42,
            loader_fn=lambda *a, **k: list(raw_rows),
            enable_quality_filters=False,
            on_document_seen=lambda c: progress1.__setitem__("seen", c),
            on_raw_document_consumed=lambda c: progress1.__setitem__("raw", c),
        )
    )
    tok_docs1 = ([*tok.encode(t), tok.eos_token_id] for t in stream1)
    uploaded_batches: list[list[str]] = []

    class FakeApi:
        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type):
            uploaded_batches.append([path_in_repo, Path(path_or_fileobj).name])

    def on_batch1(manifests, next_idx, tot_toks, tot_docs):
        upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/dummy-ds",
            hf_path_prefix="stage1",
            prune_local=True,
            compress="zstd",
            cursor_path=cursor_path,
            next_shard_index=next_idx,
            total_tokens=tot_toks,
            total_documents=tot_docs,
            seen_documents=progress1["c_seen"],
            raw_documents_consumed=progress1["c_raw"],
            hf_api=FakeApi(),
        )

    s1 = pack_token_documents_to_shards(
        tok_docs1,
        out_dir,
        vocab_size=len(tok),
        shard_prefix="stage1",
        shard_tokens=30,
        flush_every_shards=1,
        on_shard_batch=on_batch1,
    )
    import os
    assert os.environ["HF_XET_HIGH_PERFORMANCE"] == "1"
    assert any(item[1].endswith(".bin.zst") for item in uploaded_batches)
    # Local files pruned cleanly
    assert list(out_dir.glob("*.bin")) == []

    # Cursor saved and resumes from exact raw_documents_consumed without overlap/gap
    cur = load_pack_cursor(cursor_path)
    assert cur["next_shard_index"] == s1.next_shard_index
    assert cur["raw_documents_consumed"] > 0

    resumed_texts = list(
        qna.stream_weighted_corpus(
            [spec],
            max_total_documents=12,
            raw_skip_documents=cur["raw_documents_consumed"],
            seed=42,
            loader_fn=lambda *a, **k: list(raw_rows),
            enable_quality_filters=False,
        )
    )
    expected_tail = [r["text"] for r in raw_rows[cur["raw_documents_consumed"] :]]
    assert resumed_texts == expected_tail

    # Verify Stage 3 TokenSidecar manifest & binary schema compatibility
    sft_turns = qna.build_stage3_tool_and_abstention_trajectories(target_count=4)[1]
    encoded = qna.encode_sft_trajectory(sft_turns, tok, max_length=256)
    assert encoded is not None
    assert encoded["loss_mask"][0] == 0 and encoded["target_ids"][0] == -100  # <|user|> masked
    assert 1 in encoded["loss_mask"]  # assistant tokens supervised
    assert encoded["loss_mask"][-1] == 1 and encoded["target_ids"][-1] == tok.eos_token_id  # assistant stop <|eos|> supervised

    sidecar_dir = tmp_path / "sidecars"
    man_path = write_packed_binary_shard(
        [encoded["input_ids"]],
        sidecar_dir,
        shard_id="stage3_sft_00000",
        vocab_size=len(tok),
        target_id_documents=[encoded["target_ids"]],
        loss_mask_documents=[encoded["loss_mask"]],
    )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    assert man["compatibility_profile"] == "explicit_v1"
    assert man["token_dtype"] == "uint32"
    assert man["documents"]["storage"] == "uint64_offsets"
    assert man["target_ids"]["dtype"] == "int64"
    assert man["loss_mask"]["dtype"] == "uint8"
    assert hashlib.sha256((sidecar_dir / man["data_path"]).read_bytes()).hexdigest() == man["sha256"]

    # Verify zstd roundtrip
    raw_bin = sidecar_dir / man["data_path"]
    zst_p = compress_file_zstd(raw_bin)
    restored_p = decompress_file_zstd(zst_p, sidecar_dir / "restored.bin")
    assert restored_p.read_bytes() == raw_bin.read_bytes()

    # Verify CLI --dry-run works across stages 1-4 + grpo
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    monkeypatch.setattr(qna, "_load_qna_tokenizer", lambda _p: tok)
    for st in ("stage1", "stage2", "stage3", "stage4", "grpo"):
        rc = qna.main(
            [
                "--stage",
                st,
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(tmp_path / f"dry_{st}"),
                "--shard-tokens",
                "512",
                "--dry-run",
            ]
        )
        assert rc == 0


def test_stage3_assistant_stop_mask_trailing_flush_and_stage2_cli_parity(tmp_path: Path) -> None:
    tok = MockQnATokenizer()
    vocab = tok.get_vocab()
    user_id = vocab[qna.USER_TOKEN]
    assistant_id = vocab[qna.ASSISTANT_TOKEN]
    tool_open_id = vocab[qna.TOOL_OUT_OPEN_TOKEN]
    tool_close_id = vocab[qna.TOOL_OUT_CLOSE_TOKEN]
    end_id = vocab[qna.END_TOKEN]
    eos_id = tok.eos_token_id

    turns = [
        {"role": "user", "content": "Count letters."},
        {"role": "assistant", "content": "<|python|>print(3)</|python|>"},
        {"role": "tool_out", "content": "3"},
        {"role": "assistant", "content": "The answer is 3."},
    ]
    enc = qna.encode_sft_trajectory(turns, tok, max_length=256, include_document_eos=True)
    assert enc is not None

    # Every <|user|>, <|assistant|>, <|tool_out|>, </|tool_out|> token must be masked
    for idx, tid in enumerate(enc["input_ids"]):
        if tid in {user_id, assistant_id, tool_open_id, tool_close_id}:
            assert enc["loss_mask"][idx] == 0
            assert enc["target_ids"][idx] == -100

    # Assistant closing stop tokens (<|end|> and terminating <|eos|>) must be supervised
    assert enc["input_ids"][-2] == end_id
    assert enc["loss_mask"][-2] == 1 and enc["target_ids"][-2] == end_id
    assert enc["input_ids"][-1] == eos_id
    assert enc["loss_mask"][-1] == 1 and enc["target_ids"][-1] == eos_id

    # Non-divisible trailing flush: 3 shards with flush_every_shards=2
    docs = [[10, 11, 12, 13, 14] for _ in range(3)]
    cursor_path = tmp_path / "trailing_cursor.json"
    out_dir = tmp_path / "trailing_shards"
    uploaded: list[str] = []

    class FakeApi:
        def upload_file(self, *, path_or_fileobj, path_in_repo, repo_id, repo_type):
            uploaded.append(path_in_repo)

    summary = pack_token_documents_to_shards(
        docs,
        out_dir,
        vocab_size=len(tok),
        shard_prefix="stage1",
        shard_tokens=5,
        flush_every_shards=2,
        on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/dummy",
            hf_path_prefix="stage1",
            prune_local=True,
            cursor_path=cursor_path,
            next_shard_index=next_idx,
            total_tokens=tot_toks,
            total_documents=tot_docs,
            hf_api=FakeApi(),
        ),
    )
    assert summary.next_shard_index == 3
    assert len(summary.manifest_paths) == 3
    assert len([p for p in uploaded if p.endswith(".manifest.json")]) == 3
    assert list(out_dir.glob("*.bin")) == []
    cur = load_pack_cursor(cursor_path)
    assert cur["next_shard_index"] == 3
    assert cur["total_tokens"] == 15
    assert cur["total_documents"] == 3

    # TrainLM Stage 2 CLI flag parity (--stage2-math-source / --stage2-code-source)
    parsed = qna.parse_args(
        [
            "--stage",
            "stage2",
            "--output-dir",
            str(tmp_path),
            "--stage2-math-source",
            "tokyotech-llm/swallow-math-v2",
            "--stage2-code-source",
            "tokyotech-llm/swallow-code-v2",
        ]
    )
    specs = qna.build_stage2_4b_sources(math_source=parsed.math_source, code_source=parsed.code_source)
    repos = {s.repo_id for s in specs}
    assert qna.SWALLOW_MATH_V2_REPO in repos
    assert qna.SWALLOW_CODE_V2_REPO in repos


def test_qna_build_tokenizer_dry_run_and_special_ids(tmp_path: Path) -> None:
    from transformers import AutoTokenizer
    import qna_build_tokenizer as qbt

    out_dir = tmp_path / "tok_512"
    rc = qbt.main(["--dry-run", "--vocab-size", "512", "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()
    assert (out_dir / "special_tokens_map.json").is_file()

    loaded = AutoTokenizer.from_pretrained(str(out_dir))
    assert len(loaded) == 512
    ids = qbt.validate_qna_tokenizer(loaded)
    assert len(ids) == len(qbt.REQUIRED_TOOL_TOKENS)
    for idx, tok_str in enumerate(qbt.QNA_SPECIAL_TOKENS):
        assert loaded.convert_tokens_to_ids(tok_str) == idx
        assert loaded.encode(tok_str, add_special_tokens=False) == [idx]


def test_vectorized_shard_writer_exact_byte_parity(tmp_path: Path) -> None:
    import numpy as np

    docs = [[1, 2, 3, 0], [4, 5, 0]]
    tgts = [[-100, 2, 3, 0], [-100, 5, 0]]
    msks = [[0, 1, 1, 1], [0, 1, 1]]
    man_path = write_packed_binary_shard(
        docs,
        tmp_path,
        shard_id="vec_test_00000",
        vocab_size=64,
        token_dtype="uint32",
        target_id_documents=tgts,
        loss_mask_documents=msks,
    )
    man = json.loads(man_path.read_text(encoding="utf-8"))
    raw_bin = (tmp_path / man["data_path"]).read_bytes()
    raw_off = (tmp_path / man["documents"]["path"]).read_bytes()
    raw_tgt = (tmp_path / man["target_ids"]["path"]).read_bytes()
    raw_msk = (tmp_path / man["loss_mask"]["path"]).read_bytes()

    assert raw_bin == np.asarray([1, 2, 3, 0, 4, 5, 0], dtype="<u4").tobytes()
    assert raw_off == np.asarray([0, 4, 7], dtype="<u8").tobytes()
    assert raw_tgt == np.asarray([-100, 2, 3, 0, -100, 5, 0], dtype="<i8").tobytes()
    assert raw_msk == np.asarray([0, 1, 1, 1, 0, 1, 1], dtype=np.uint8).tobytes()
    assert hashlib.sha256(raw_bin).hexdigest() == man["sha256"]
    assert hashlib.sha256(raw_off).hexdigest() == man["documents"]["sha256"]
    assert hashlib.sha256(raw_tgt).hexdigest() == man["target_ids"]["sha256"]
    assert hashlib.sha256(raw_msk).hexdigest() == man["loss_mask"]["sha256"]


def test_multiworker_stage1_packing_trailing_flush_and_cursor(tmp_path: Path) -> None:
    import qna_build_tokenizer as qbt
    from qna_shard_writer import AsyncShardBatchUploader

    tok_dir = tmp_path / "tok"
    assert qbt.main(["--dry-run", "--vocab-size", "1024", "--output-dir", str(tok_dir)]) == 0
    tok = qna._load_qna_tokenizer(tok_dir)

    raw_rows = [
        {"text": f"Transformers process packed sequence document {i} cleanly with uint64 offsets."}
        for i in range(12)
    ]
    spec = qna.CorpusSourceSpec(repo_id="dummy/s1", weight=1.0, text_columns=("text",))
    cursor_path = tmp_path / "cursor.json"
    out_dir = tmp_path / "shards"
    progress = {"raw": 0, "seen": 0, "c_raw": 0, "c_seen": 0}

    def track(it):
        for x in it:
            progress["c_raw"] = progress["raw"]
            progress["c_seen"] = progress["seen"]
            yield x

    stream = track(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=tok_dir,
            eos_id=int(tok.eos_token_id),
            workers=2,
            doc_batch_size=4,
            max_total_documents=12,
            seed=42,
            loader_fn=lambda *a, **k: list(raw_rows),
            enable_quality_filters=False,
            on_document_seen=lambda c: progress.__setitem__("seen", c),
            on_raw_document_consumed=lambda c: progress.__setitem__("raw", c),
        )
    )
    uploader = AsyncShardBatchUploader(maxsize=1)
    try:
        summary = pack_token_documents_to_shards(
            stream,
            out_dir,
            vocab_size=len(tok),
            shard_prefix="stage1",
            shard_tokens=30,
            flush_every_shards=2,
            on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: uploader.submit(
                manifest_paths=manifests,
                prune_local=False,
                cursor_path=cursor_path,
                next_shard_index=next_idx,
                total_tokens=tot_toks,
                total_documents=tot_docs,
                seen_documents=progress["c_seen"],
                raw_documents_consumed=progress["c_raw"],
            ),
        )
    finally:
        uploader.close()

    assert summary.total_documents == 12
    assert len(summary.manifest_paths) >= 3
    cur = load_pack_cursor(cursor_path)
    assert cur["next_shard_index"] == summary.next_shard_index
    assert cur["total_tokens"] == summary.total_tokens
    assert cur["total_documents"] == 12
    assert cur["raw_documents_consumed"] == 12


def test_stage3_non_truncation_skip_default_and_opt_in() -> None:
    tok = MockQnATokenizer()
    long_turns = [
        {"role": "user", "content": "Explain attention."},
        {"role": "assistant", "content": " ".join([f"word{i}" for i in range(60)])},
    ]
    assert qna.encode_sft_trajectory(long_turns, tok, max_length=32) is None
    truncated = qna.encode_sft_trajectory(
        long_turns, tok, max_length=32, skip_if_exceeds_max_length=False
    )
    assert truncated is not None
    assert len(truncated["input_ids"]) == 32


def test_qna_notebooks_nbformat4_and_cli_parity() -> None:
    import re
    import shlex
    import qna_build_tokenizer as qbt

    nb_dir = Path(__file__).resolve().parents[1] / "notebooks" / "qna"
    expected = (
        "01_qna_tokenizer_32k.ipynb",
        "02_qna_sft_stage3_and_stage4_prep.ipynb",
        "03_qna_stage2_midtrain_4b_prep.ipynb",
        "04_qna_stage1_pretrain_21b_prep.ipynb",
    )
    for name in expected:
        nb_path = nb_dir / name
        assert nb_path.is_file(), f"Missing notebook {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        for cell in nb["cells"]:
            src_all = "".join(cell["source"])
            assert "google.colab.drive" not in src_all
            assert "/content/drive" not in src_all
            if cell["cell_type"] == "code":
                assert cell["outputs"] == []
                for script_name, parser_fn in (
                    ("qna_build_tokenizer.py", qbt.parse_args),
                    ("qna_prepare_data.py", qna.parse_args),
                ):
                    if script_name in src_all:
                        # Extract python3 <script> ... command string and verify all --flags parse
                        for m in re.finditer(rf'f"python3 {re.escape(script_name)} ([^"]+)"', src_all):
                            cmd_body = re.sub(r"\{[^}]+\}", "DUMMY", m.group(1))
                            # Replace multiline f-string concatenation artifacts
                            cmd_body = cmd_body.replace('"\n    f"', " ").replace('"\n        f"', " ")
                            tokens = shlex.split(cmd_body)
                            parser_fn(tokens)


def test_dual_count_and_time_flush_triggers(tmp_path: Path) -> None:
    import time

    batches: list[list[str]] = []

    def slow_docs():
        for i in range(3):
            if i == 2:
                time.sleep(0.06)
            yield [10, 11, 12, 13, 14]

    summary = pack_token_documents_to_shards(
        slow_docs(),
        tmp_path,
        vocab_size=64,
        token_dtype="uint16",
        shard_prefix="stage1",
        shard_tokens=5,
        flush_every_shards=10,
        flush_interval_seconds=0.04,
        on_shard_batch=lambda mpaths, _idx, _t, _d: batches.append([p.name for p in mpaths]),
    )
    assert summary.next_shard_index == 3
    # Time threshold triggered an intermediate flush before count=10 was reached
    assert len(batches) >= 2
    assert sum(len(b) for b in batches) == 3


def test_atomic_cumulative_manifest_and_cold_vm_hf_resume(tmp_path: Path) -> None:
    from qna_shard_writer import load_hf_resume_state

    # In-memory fake HF Hub storing committed files
    hub_files: dict[str, bytes] = {}

    class FakeCommitHubApi:
        def create_commit(self, *, repo_id, operations, commit_message, repo_type="dataset", token=None):
            for op in operations:
                hub_files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()

        def list_repo_files(self, *, repo_id, repo_type="dataset"):
            return sorted(hub_files.keys())

        def download_json(self, path_in_repo):
            if path_in_repo not in hub_files:
                raise FileNotFoundError(path_in_repo)
            return json.loads(hub_files[path_in_repo].decode("utf-8"))

    api = FakeCommitHubApi()
    raw_rows = [
        {"text": f"Unique document {i} explaining packed binary shards and atomic commits."}
        for i in range(10)
    ]
    spec = qna.CorpusSourceSpec(repo_id="dummy/ds", weight=1.0, text_columns=("text",))
    tok = MockQnATokenizer()

    # Run 1 on VM-A: produce first 2 shards (4 docs) and commit atomically
    vm_a_dir = tmp_path / "vm_a"
    committed_a: list[dict] = []
    prog_a = {"raw": 0, "seen": 0, "offsets": {}, "c_raw": 0, "c_seen": 0, "c_offsets": {}}

    def track_a(it):
        for x in it:
            prog_a["c_raw"] = prog_a["raw"]
            prog_a["c_seen"] = prog_a["seen"]
            prog_a["c_offsets"] = dict(prog_a["offsets"])
            yield x

    stream_a = track_a(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=None,
            eos_id=tok.eos_token_id,
            workers=1,
            doc_batch_size=1,
            max_total_documents=4,
            seed=42,
            loader_fn=lambda *a, **k: list(raw_rows),
            enable_quality_filters=False,
            on_document_seen=lambda c: prog_a.__setitem__("seen", c),
            on_raw_document_consumed=lambda c: prog_a.__setitem__("raw", c),
            on_source_offsets=lambda o: prog_a.__setitem__("offsets", o),
        )
    )
    pack_token_documents_to_shards(
        stream_a,
        vm_a_dir,
        vocab_size=len(tok),
        token_dtype="uint16",
        shard_prefix="stage1",
        shard_tokens=10,  # ~2 docs per shard -> 2 shards
        flush_every_shards=1,
        on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/qna-ds",
            hf_path_prefix="stage1_21b",
            prune_local=True,
            compress="zstd",
            zstd_level=3,
            stage="stage1",
            next_shard_index=next_idx,
            total_tokens=tot_toks,
            total_documents=tot_docs,
            seen_documents=prog_a["c_seen"],
            raw_documents_consumed=prog_a["c_raw"],
            source_offsets=prog_a["c_offsets"],
            committed_shards=committed_a,
            hf_api=api,
        ),
    )

    assert "stage1_21b/manifest.json" in hub_files
    assert "_state/stage1_21b_cursor.json" in hub_files
    assert any(k.endswith(".bin.zst") for k in hub_files)
    assert any(k.endswith(".documents.u64.zst") for k in hub_files)
    assert list(vm_a_dir.glob("*.bin")) == []

    # Run 2 on brand-new cold VM-B (empty local disk): auto-resume from HF Hub
    vm_b_dir = tmp_path / "vm_b"
    resumed = load_hf_resume_state(
        "owner/qna-ds",
        path_prefix="stage1_21b",
        stage="stage1",
        hf_api=api,
    )
    assert resumed["next_shard_index"] == len(committed_a)
    assert resumed["raw_documents_consumed"] == 4
    assert resumed["source_offsets"][qna._source_key(spec, 0)] == 4

    committed_b = list(resumed["committed_shards"])
    prog_b = {
        "raw": resumed["raw_documents_consumed"],
        "seen": resumed["seen_documents"],
        "offsets": dict(resumed["source_offsets"]),
        "c_raw": resumed["raw_documents_consumed"],
        "c_seen": resumed["seen_documents"],
        "c_offsets": dict(resumed["source_offsets"]),
    }

    def track_b(it):
        for x in it:
            prog_b["c_raw"] = prog_b["raw"]
            prog_b["c_seen"] = prog_b["seen"]
            prog_b["c_offsets"] = dict(prog_b["offsets"])
            yield x

    stream_b = track_b(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=None,
            eos_id=tok.eos_token_id,
            workers=1,
            doc_batch_size=1,
            raw_skip_documents=resumed["raw_documents_consumed"],
            source_offsets=resumed["source_offsets"],
            seed=42,
            loader_fn=lambda *a, **k: list(raw_rows),
            enable_quality_filters=False,
            on_document_seen=lambda c: prog_b.__setitem__("seen", resumed["seen_documents"] + c),
            on_raw_document_consumed=lambda c: prog_b.__setitem__("raw", c),
            on_source_offsets=lambda o: prog_b.__setitem__("offsets", o),
        )
    )
    s_b = pack_token_documents_to_shards(
        stream_b,
        vm_b_dir,
        vocab_size=len(tok),
        token_dtype="uint16",
        shard_prefix="stage1",
        shard_tokens=10,
        start_shard_index=resumed["next_shard_index"],
        flush_every_shards=2,
        on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/qna-ds",
            hf_path_prefix="stage1_21b",
            prune_local=True,
            compress="zstd",
            zstd_level=3,
            stage="stage1",
            next_shard_index=next_idx,
            total_tokens=resumed["total_tokens"] + tot_toks,
            total_documents=resumed["total_documents"] + tot_docs,
            seen_documents=prog_b["c_seen"],
            raw_documents_consumed=prog_b["c_raw"],
            source_offsets=prog_b["c_offsets"],
            committed_shards=committed_b,
            hf_api=api,
        ),
    )
    assert s_b.total_documents == 6  # remaining docs 4..9 -> zero duplicates, zero skips
    cum_manifest = json.loads(hub_files["stage1_21b/manifest.json"].decode("utf-8"))
    assert cum_manifest["shard_count"] == len(committed_b)
    assert cum_manifest["total_documents"] == 10
    shard_ids = [s["shard_id"] for s in cum_manifest["shards"]]
    assert shard_ids == [f"stage1_{i:05d}" for i in range(len(committed_b))]


def test_quiet_logging_progress_reporter_and_raw_tokenizer_parity(tmp_path: Path) -> None:
    import logging
    import os
    from transformers import AutoTokenizer
    import qna_build_tokenizer as qbt

    qna.configure_quiet_logging(verbose=False)
    assert os.environ.get("TQDM_DISABLE") == "1"
    assert logging.getLogger("httpx").level == logging.ERROR

    tok_dir = tmp_path / "tok"
    assert qbt.main(["--dry-run", "--vocab-size", "512", "--output-dir", str(tok_dir)]) == 0
    raw_tok = qna._load_worker_fast_tokenizer(str(tok_dir))
    auto_tok = AutoTokenizer.from_pretrained(str(tok_dir))

    samples = [
        "Transformers process uint16 shards cleanly.",
        "<|user|>Count r in strawberry<|end|><|assistant|><|python|>print(3)</|python|>",
    ]
    raw_docs = qna._batch_tokenize_texts(samples, raw_tok, int(auto_tok.eos_token_id))
    auto_docs = qna._batch_tokenize_texts(samples, auto_tok, int(auto_tok.eos_token_id))
    assert raw_docs == auto_docs

    rep = qna._QnaProgressReporter(
        stage="stage1",
        prev_tokens=1_000_000_000,
        target_tokens=21_000_000_000,
        log_interval_seconds=15.0,
    )
    line = rep.format_line(run_tokens=250_000_000, run_docs=800_000, shards_packed=25)
    assert "[qna:stage1]" in line
    assert "tokens=1.25B/21.00B" in line
    assert "tok/s" in line
    assert "docs/s" in line
    assert "eta=" in line


def test_parquet_o1_row_group_resume_zero_duplicates_and_skips(tmp_path: Path) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from qna_shard_writer import load_hf_resume_state

    # Create 2 real Parquet files, each with 2 row groups of 3 rows (12 unique docs total)
    pq_dir = tmp_path / "parquet_src"
    pq_dir.mkdir()
    all_texts: list[str] = []
    pq_files: list[str] = []
    idx = 0
    for f_i in range(2):
        fpath = pq_dir / f"part_{f_i:02d}.parquet"
        writer = pq.ParquetWriter(fpath, pa.schema([("text", pa.string())]))
        for rg_i in range(2):
            batch_texts = [
                f"Parquet doc {idx + j} in file {f_i} rowgroup {rg_i} testing O1 resume."
                for j in range(3)
            ]
            all_texts.extend(batch_texts)
            writer.write_table(pa.table({"text": batch_texts}))
            idx += 3
        writer.close()
        pq_files.append(str(fpath))

    tok = MockQnATokenizer()
    spec = qna.CorpusSourceSpec(
        repo_id="dummy/parquet_ds",
        weight=1.0,
        text_columns=("text",),
        local_files=tuple(pq_files),
    )
    skey = qna._source_key(spec, 0)

    # Baseline uninterrupted run (all 12 docs)
    baseline_docs = list(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=None,
            eos_id=tok.eos_token_id,
            workers=1,
            doc_batch_size=2,
            prefetch_dir=tmp_path / "pf_base",
            enable_quality_filters=False,
        )
    )
    assert len(baseline_docs) == 12

    # In-memory fake HF Hub
    hub_files: dict[str, bytes] = {}

    class FakeHub:
        def create_commit(self, *, repo_id, operations, commit_message, repo_type="dataset", token=None):
            for op in operations:
                hub_files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()

        def list_repo_files(self, *, repo_id, repo_type="dataset"):
            return sorted(hub_files.keys())

        def download_json(self, path_in_repo):
            if path_in_repo not in hub_files:
                raise FileNotFoundError(path_in_repo)
            return json.loads(hub_files[path_in_repo].decode("utf-8"))

    api = FakeHub()

    # Run 1: stop mid-file-1 / mid-row-group (after 7 docs: file 0 (6 docs) + file 1 rg 0 row 0 (1 doc))
    vm1_dir = tmp_path / "vm1"
    committed_1: list[dict] = []
    prog1: dict = {"latest_cursors": {}, "committed_cursors": {}, "seen": 0, "c_seen": 0, "raw": 0, "c_raw": 0}

    def on_doc1(sk, rc, tlen):
        prev_t = (prog1["latest_cursors"].get(sk) or {}).get("tokens_emitted", 0)
        prog1["latest_cursors"][sk] = {
            "exhausted": bool(rc["exhausted"]),
            "file_idx": int(rc["file_idx"]),
            "row_group": int(rc["row_group"]),
            "row_offset": int(rc["row_offset"]),
            "tokens_emitted": int(prev_t) + int(tlen),
        }

    def track1(it):
        for x in it:
            prog1["committed_cursors"] = {k: dict(v) for k, v in prog1["latest_cursors"].items()}
            prog1["c_seen"] = prog1["seen"]
            prog1["c_raw"] = prog1["raw"]
            yield x
        prog1["committed_cursors"] = {k: dict(v) for k, v in prog1["latest_cursors"].items()}
        prog1["c_seen"] = prog1["seen"]
        prog1["c_raw"] = prog1["raw"]

    s1 = track1(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=None,
            eos_id=tok.eos_token_id,
            workers=1,
            doc_batch_size=2,
            max_total_documents=7,
            prefetch_dir=tmp_path / "pf1",
            enable_quality_filters=False,
            on_document_seen=lambda c: prog1.__setitem__("seen", c),
            on_raw_document_consumed=lambda c: prog1.__setitem__("raw", c),
            on_doc_cursor=on_doc1,
        )
    )
    sum1 = pack_token_documents_to_shards(
        s1,
        vm1_dir,
        vocab_size=len(tok),
        token_dtype="uint16",
        shard_prefix="stage1",
        shard_tokens=50,
        flush_every_shards=1,
        on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/qna",
            hf_path_prefix="stage1_21b",
            prune_local=False,
            compress="zstd",
            stage="stage1",
            next_shard_index=next_idx,
            total_tokens=tot_toks,
            total_documents=tot_docs,
            seen_documents=prog1["c_seen"],
            raw_documents_consumed=prog1["c_raw"],
            cursors=prog1["committed_cursors"],
            committed_shards=committed_1,
            hf_api=api,
        ),
    )

    # Verify O(1) cursor saved at file_idx=1, row_group=0, row_offset=1
    resumed = load_hf_resume_state("owner/qna", path_prefix="stage1_21b", stage="stage1", hf_api=api)
    cur_s0 = resumed["cursors"][skey]
    assert (cur_s0["file_idx"], cur_s0["row_group"], cur_s0["row_offset"]) == (1, 0, 1)

    # Corrupt file 0 to PROVE Run 2 jumps O(1) straight to file_idx=1 without opening file 0
    Path(pq_files[0]).write_bytes(b"CORRUPTED_FILE_0")

    vm2_dir = tmp_path / "vm2"
    committed_2 = list(resumed["committed_shards"])
    prog2 = {
        "latest_cursors": {k: dict(v) for k, v in resumed["cursors"].items()},
        "committed_cursors": {k: dict(v) for k, v in resumed["cursors"].items()},
        "seen": resumed["seen_documents"],
        "c_seen": resumed["seen_documents"],
        "raw": resumed["raw_documents_consumed"],
        "c_raw": resumed["raw_documents_consumed"],
    }

    def on_doc2(sk, rc, tlen):
        prev_t = (prog2["latest_cursors"].get(sk) or {}).get("tokens_emitted", 0)
        prog2["latest_cursors"][sk] = {
            "exhausted": bool(rc["exhausted"]),
            "file_idx": int(rc["file_idx"]),
            "row_group": int(rc["row_group"]),
            "row_offset": int(rc["row_offset"]),
            "tokens_emitted": int(prev_t) + int(tlen),
        }

    def track2(it):
        for x in it:
            prog2["committed_cursors"] = {k: dict(v) for k, v in prog2["latest_cursors"].items()}
            prog2["c_seen"] = prog2["seen"]
            prog2["c_raw"] = prog2["raw"]
            yield x
        prog2["committed_cursors"] = {k: dict(v) for k, v in prog2["latest_cursors"].items()}
        prog2["c_seen"] = prog2["seen"]
        prog2["c_raw"] = prog2["raw"]

    s2 = track2(
        qna.stream_tokenized_documents_parallel(
            [spec],
            tokenizer=tok,
            tokenizer_dir=None,
            eos_id=tok.eos_token_id,
            workers=1,
            doc_batch_size=2,
            cursors=resumed["cursors"],
            prefetch_dir=tmp_path / "pf2",
            enable_quality_filters=False,
            on_document_seen=lambda c: prog2.__setitem__("seen", resumed["seen_documents"] + c),
            on_raw_document_consumed=lambda c: prog2.__setitem__("raw", resumed["raw_documents_consumed"] + c),
            on_doc_cursor=on_doc2,
        )
    )
    sum2 = pack_token_documents_to_shards(
        s2,
        vm2_dir,
        vocab_size=len(tok),
        token_dtype="uint16",
        shard_prefix="stage1",
        shard_tokens=50,
        start_shard_index=resumed["next_shard_index"],
        flush_every_shards=1,
        on_shard_batch=lambda manifests, next_idx, tot_toks, tot_docs: upload_and_prune_shard_batch(
            manifests,
            hf_upload_repo="owner/qna",
            hf_path_prefix="stage1_21b",
            prune_local=False,
            compress="zstd",
            stage="stage1",
            next_shard_index=next_idx,
            total_tokens=resumed["total_tokens"] + tot_toks,
            total_documents=resumed["total_documents"] + tot_docs,
            seen_documents=prog2["c_seen"],
            raw_documents_consumed=prog2["c_raw"],
            cursors=prog2["committed_cursors"],
            committed_shards=committed_2,
            hf_api=api,
        ),
    )

    assert sum1.total_documents == 7
    assert sum2.total_documents == 5

    # Reconstruct exact token stream from Run 1 + Run 2 shards and verify 100% equality with baseline
    reconstructed: list[int] = []
    for dpath in (vm1_dir, vm2_dir):
        for bpath in sorted(dpath.glob("*.bin")):
            reconstructed.extend(np.frombuffer(bpath.read_bytes(), dtype="<u2").tolist())
    expected_tokens = [t for doc in baseline_docs for t in doc]
    assert reconstructed == expected_tokens

    cum_manifest = json.loads(hub_files["stage1_21b/manifest.json"].decode("utf-8"))
    assert cum_manifest["compatibility_profile"] == "explicit_v1"
    assert cum_manifest["total_documents"] == 12
    assert cum_manifest["total_tokens"] == len(expected_tokens)
    final_cur = load_hf_resume_state("owner/qna", path_prefix="stage1_21b", stage="stage1", hf_api=api)
    assert final_cur["cursors"][skey]["exhausted"] is True




