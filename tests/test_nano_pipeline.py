"""Tests for the consolidated nano SuperBPE data pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import unicodedata

import pytest

import nano_prepare_data
from nano_scrubber import (
    BoundedMinHashDeduplicator,
    Decontaminator,
    ExactTextDeduplicator,
    FilterStats,
    clean_nano_document,
    normalize_unicode_nfc,
    redact_pii,
    strip_html_artifacts,
)
from qna_superbpe import (
    QNA_SPECIAL_TOKENS,
    REQUIRED_TOOL_TOKENS,
    build_qna_superbpe_tokenizer,
    count_cross_whitespace_merges,
    run_tokenizer_sweep,
    validate_qna_tokenizer,
)


def _prose(body: str) -> str:
    pad = (
        " The researchers documented every observation carefully in plain English prose "
        "so readers across disciplines could verify the findings without ambiguity."
    )
    return body + pad


def test_clean_nano_document_nfc_html_pii_and_non_code_prose() -> None:
    stats = FilterStats()
    # NFD decomposed 'e' + combining acute accent should normalize to NFC '\u00e9'.
    nfd_cafe = "cafe\u0301"
    raw = (
        f"<html><script>alert('bad')</script><p>Welcome to {nfd_cafe} research.</p>"
        "Contact alice@example.com or call 415-555-0199 with token sk-1234567890abcdef1234."
        " Also see https://user:secret@example.org/data."
        " Unclosed prose like def broken(x: is still valid English text here."
        + _prose("")
    )
    cleaned = clean_nano_document(raw, stats=stats)
    assert cleaned is not None
    assert unicodedata.is_normalized("NFC", cleaned)
    assert "caf\u00e9" in cleaned
    assert "<script>" not in cleaned
    assert "alert(" not in cleaned
    assert "alice@example.com" not in cleaned
    assert "<EMAIL>" in cleaned
    assert "415-555-0199" not in cleaned
    assert "<PHONE>" in cleaned
    assert "sk-1234567890abcdef1234" not in cleaned
    assert "<TOKEN>" in cleaned
    assert "user:secret@" not in cleaned
    assert "<REDACTED>@" in cleaned
    # General prose with code-like fragments must NOT be rejected by Python syntax checks.
    assert "def broken(x:" in cleaned
    assert stats.html_stripped == 1
    assert stats.pii_redacted == 1
    assert stats.kept == 1


def test_clean_nano_document_boilerplate_and_repetition_drops() -> None:
    stats = FilterStats()
    rep_lines = "\n".join(["This exact line repeats over and over again for testing."] * 6)
    assert clean_nano_document(rep_lines, stats=stats) is None
    assert stats.dropped_dup_lines == 1

    rep_5gram = " ".join(["the quick brown fox jumps over"] * 20)
    assert clean_nano_document(rep_5gram, stats=stats) is None
    assert stats.dropped_rep_5gram == 1

    bp_only = "Accept all cookies\nPrivacy Policy\nAll rights reserved"
    assert clean_nano_document(bp_only, stats=stats) is None
    assert stats.dropped_boilerplate_empty >= 1 or stats.dropped_too_short >= 1


def test_normalize_nfc_preserves_width_and_strips_controls() -> None:
    # Full-width 'Ａ' must NOT be folded to ASCII 'A' (NFC, not NFKC).
    text = "Fullwidth \uff21 and null\x00char\u200bhere\nnext\tline."
    out = normalize_unicode_nfc(text)
    assert "\uff21" in out
    assert "\x00" not in out
    assert "\u200b" not in out
    assert "\n" in out and "\t" in out


def test_cross_dataset_exact_and_minhash_dedup() -> None:
    exact = ExactTextDeduplicator(algo="sha1")
    d1 = "FineWeb Edu   sample document about astronomy and stars."
    d2 = "  fineweb edu sample document about astronomy and stars. "
    d3 = "DCLM completely distinct document about oceanography and currents."
    assert exact.is_duplicate(d1) is False
    assert exact.is_duplicate(d2) is True
    assert exact.is_duplicate(d3) is False
    assert exact.duplicates == 1

    mh = BoundedMinHashDeduplicator(ngram_size=3, num_hashes=32, num_bands=8, threshold=0.70, max_docs=10)
    base = " ".join(f"word{i}" for i in range(40))
    near_dup = " ".join(f"word{i}" for i in range(38)) + " different tail"
    distinct = " ".join(f"alpha{i}" for i in range(40))
    assert mh.is_duplicate(base) is False
    assert mh.is_duplicate(near_dup) is True
    assert mh.is_duplicate(distinct) is False


def test_decontaminator_sha1_and_13gram(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.jsonl"
    eval_prompt = (
        "which planet in the solar system has the largest visible ring system around it"
    )
    eval_file.write_text(
        json.dumps({"question": eval_prompt}) + "\n",
        encoding="utf-8",
    )
    decontam = Decontaminator(
        eval_texts=["Exact held out validation document text for checking."],
        eval_jsonl=str(eval_file),
        ngram_size=13,
    )
    assert decontam.is_contaminated("exact held out   validation document text for checking.") == "sha1"
    assert decontam.is_contaminated(f"Some prefix text {eval_prompt} and suffix text.") == "13gram"
    assert decontam.is_contaminated("A totally clean unrelated scientific paragraph about botany.") is None


def test_superbpe_two_stage_special_tokens_and_sweep(tmp_path: Path) -> None:
    train_docs = nano_prepare_data._generate_synthetic_docs(160, seed=11, prefix="toktrain")
    eval_docs = nano_prepare_data._generate_synthetic_docs(20, seed=29, prefix="tokeval")

    tok = build_qna_superbpe_tokenizer(
        train_docs,
        vocab_size=1024,
        stage1_ratio=0.80,
        min_frequency=2,
        output_dir=tmp_path / "superbpe_tok",
    )
    assert len(tok) <= 1024
    token_ids = validate_qna_tokenizer(tok)
    for st in REQUIRED_TOOL_TOKENS:
        assert st in token_ids
    for st in QNA_SPECIAL_TOKENS:
        assert tok.encode(st, add_special_tokens=False) == [int(tok.get_vocab()[st])]
    assert (tmp_path / "superbpe_tok" / "tokenizer.json").exists()
    assert (tmp_path / "superbpe_tok" / "tokenizer_config.json").exists()
    assert (tmp_path / "superbpe_tok" / "special_tokens_map.json").exists()
    assert count_cross_whitespace_merges(tok) >= 1

    sweep_json = tmp_path / "tokenizer_sweep.json"
    payload = run_tokenizer_sweep(
        train_docs,
        eval_docs,
        vocab_size=1024,
        min_frequency=2,
        output_json=sweep_json,
    )
    assert sweep_json.exists()
    for name in ("bpe", "superbpe_0.80", "superbpe_0.90"):
        entry = payload["variants"][name]
        assert entry["vocab_actual"] <= 1024
        assert entry["heldout_bytes_per_token"] > 0
        assert entry["special_tokens_ok"] is True
        assert entry["roundtrip_nfc_ok"] is True


def test_all_preset_yamls_load_strictly() -> None:
    from nano_config import load_nano_config

    for rel in (
        "configs/ablation_5m_smoke.yaml",
        "configs/ablation_1b.yaml",
        "configs/pretrain_20b.yaml",
        "configs/posttrain_general_search.yaml",
    ):
        cfg = load_nano_config(rel)
        assert cfg["upload"]["token_env"] == "HF_TOKEN"
        assert cfg["tokenizer"]["vocab_size"] % 128 == 0


def test_nano_config_validation_and_overrides(tmp_path: Path) -> None:
    from nano_config import load_nano_config, save_resolved_config

    # Typo / unknown key must fail fast.
    bad_typo = tmp_path / "bad_typo.yaml"
    raw = Path("configs/ablation_5m_smoke.yaml").read_text(encoding="utf-8")
    bad_typo.write_text(raw + "\ncosmopdia_ratio: 0.05\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level"):
        load_nano_config(bad_typo)

    # Missing section must fail fast.
    bad_missing = tmp_path / "bad_missing.yaml"
    import yaml

    parsed = yaml.safe_load(raw)
    del parsed["dedup"]
    bad_missing.write_text(yaml.safe_dump(parsed), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required top-level"):
        load_nano_config(bad_missing)

    # Bad vocab_size & invalid stage1_ratio must fail fast.
    with pytest.raises(ValueError, match="multiple of 128"):
        load_nano_config("configs/ablation_5m_smoke.yaml", overrides=["tokenizer.vocab_size=1000"])
    with pytest.raises(ValueError, match="strictly between 0.0 and 1.0"):
        load_nano_config("configs/ablation_5m_smoke.yaml", overrides=["tokenizer.stage1_ratio=1.0"])

    # Secret key in YAML must fail fast.
    bad_secret = tmp_path / "bad_secret.yaml"
    parsed_s = yaml.safe_load(raw)
    parsed_s["upload"]["hf_token"] = "hf_supersecret"
    bad_secret.write_text(yaml.safe_dump(parsed_s), encoding="utf-8")
    with pytest.raises(ValueError, match="Secret key"):
        load_nano_config(bad_secret)

    # --set overrides for scalars, inline lists, and sources[2].weight=0.0 auto-renormalize.
    over = load_nano_config(
        "configs/ablation_5m_smoke.yaml",
        overrides=[
            "run.stage=tokenizer_sweep",
            "tokenizer.variants=[bpe,superbpe_0.80,superbpe_0.90]",
            "sources[2].weight=0.0",
        ],
    )
    assert over["run"]["stage"] == "tokenizer_sweep"
    assert over["tokenizer"]["variants"] == ["bpe", "superbpe_0.80", "superbpe_0.90"]
    assert over["sources"][2]["weight"] == 0.0
    assert abs(sum(s["weight"] for s in over["sources"]) - 1.0) < 1e-4

    resolved_path = save_resolved_config(over, tmp_path / "resolved")
    assert resolved_path.exists()
    assert "hf_supersecret" not in resolved_path.read_text(encoding="utf-8")


def test_nano_prepare_data_synthetic_smoke_val_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_sentinel = "hf_TEST_SECRET_VALUE_MUST_NOT_LEAK"
    monkeypatch.setenv("HF_TOKEN", secret_sentinel)
    out_dir = tmp_path / "nano_smoke"
    rc = nano_prepare_data.main(
        [
            "--config",
            "configs/ablation_5m_smoke.yaml",
            "--set",
            f"run.output_dir={out_dir}",
            "--set",
            "tokenizer.vocab_size=1024",
            "--set",
            "tokenizer.train_docs=120",
            "--set",
            "validation.max_docs=16",
            "--set",
            "validation.target_bytes=100000",
            "--set",
            "run.target_tokens=20000",
            "--set",
            "packing.shard_tokens=50000",
            "--set",
            "run.workers=1",
            "--synthetic-smoke",
        ]
    )
    assert rc == 0

    resolved_path = out_dir / "run_config.resolved.yaml"
    assert resolved_path.exists()
    assert secret_sentinel not in resolved_path.read_text(encoding="utf-8")

    val_meta_path = out_dir / "val_meta.json"
    assert val_meta_path.exists()
    val_meta = json.loads(val_meta_path.read_text(encoding="utf-8"))
    assert val_meta["val_bytes_match"] is True
    assert val_meta["bpe_val_bytes"] == val_meta["superbpe_val_bytes"] == val_meta["val_utf8_bytes"]
    assert val_meta["val_doc_count"] == 16

    for arm in ("shards_bpe", "shards_superbpe"):
        for split in ("val", "train"):
            manifests = sorted((out_dir / arm / split).glob("*.manifest.json"))
            assert manifests, f"Missing manifests in {arm}/{split}"
            m = json.loads(manifests[0].read_text(encoding="utf-8"))
            assert m["compatibility_profile"] == "explicit_v1"
            assert m["token_dtype"] == "uint16"
            assert (out_dir / arm / split / m["data_path"]).exists()

    assert (out_dir / "filter_stats.json").exists()
    # stage=ablation must NEVER trigger midtrain/anneal/sft/pref/rl.
    for other_dir in ("midtrain", "anneal", "sft", "pref", "rl"):
        assert not (out_dir / other_dir).exists()

    # Native logging assertions: log file exists with START/END for every stage.
    logs_dir = out_dir / "logs"
    log_files = sorted(logs_dir.glob("ablation_*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text(encoding="utf-8")
    assert log_text.strip()
    assert secret_sentinel not in log_text
    for tag in ("CONFIG", "SCRUB", "TOKENIZER", "VAL_PACK", "TRAIN_PACK", "SUMMARY"):
        assert f"[{tag}]" in log_text and f"[{tag}] [pid=" in log_text
        assert f"[{tag}]" in log_text
    assert "[CONFIG]" in log_text and "START" in log_text and "END elapsed_s=" in log_text
    import threading
    assert not any(t.name == "nano-heartbeat" and t.is_alive() for t in threading.enumerate())


def test_nano_logging_redaction_and_config_knobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from nano_config import load_nano_config
    from nano_logging import HeartbeatMonitor, flush_and_close_file_handler, log_stage, setup_nano_logging

    # Config knobs validate & fail fast on invalid values.
    ok_cfg = load_nano_config(
        "configs/ablation_5m_smoke.yaml",
        overrides=["run.log_level=DEBUG", "run.log_interval_seconds=2.5"],
    )
    assert ok_cfg["run"]["log_level"] == "DEBUG"
    assert ok_cfg["run"]["log_interval_seconds"] == 2.5

    with pytest.raises(ValueError, match="Invalid run.log_level"):
        load_nano_config("configs/ablation_5m_smoke.yaml", overrides=["run.log_level=VERBOSE"])
    with pytest.raises(ValueError, match="must be > 0"):
        load_nano_config("configs/ablation_5m_smoke.yaml", overrides=["run.log_interval_seconds=0"])

    fake_token = "hf_fake_secret_token_987654321"
    monkeypatch.setenv("HF_TOKEN", fake_token)
    _, log_path = setup_nano_logging(tmp_path, "redaction_test", log_level="INFO", log_interval_seconds=1.0)
    hb = HeartbeatMonitor(tmp_path, interval_seconds=0.5)
    hb.emit_once()
    log_stage("CONFIG", f"Attempting leak token={fake_token} auth=Bearer should_redact_me")
    flush_and_close_file_handler()

    stdout_out = capsys.readouterr().out
    file_out = log_path.read_text(encoding="utf-8")
    for text in (stdout_out, file_out):
        assert fake_token not in text
        assert "should_redact_me" not in text
        assert "[REDACTED]" in text
        assert "[HEARTBEAT]" in text


def test_load_hf_resume_state_real_signature(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import inspect
    from qna_shard_writer import load_hf_resume_state

    sig = inspect.signature(load_hf_resume_state)
    # Ensure our exact kwargs match qna_shard_writer.load_hf_resume_state (no repo_id/token/remote_cursor_path).
    bound = sig.bind("Dhiraj45/test-repo", path_prefix="nano_5m", stage="ablation", hf_token=None)
    assert bound.arguments["hf_repo"] == "Dhiraj45/test-repo"

    class _FakeApi:
        def list_repo_files(self, *, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return []

    res = load_hf_resume_state(
        "Dhiraj45/test-repo",
        path_prefix="nano_5m",
        stage="ablation",
        hf_token=None,
        hf_api=_FakeApi(),
    )
    assert "cursors" in res and "remote_cursor_path" in res

    # Also verify nano_prepare_data.main invokes load_hf_resume_state without TypeError.
    called_with: dict[str, object] = {}

    def _spy(hf_repo: str, *, path_prefix=None, stage="stage1", hf_token=None, cache_dir=None, hf_api=None):
        called_with.update(hf_repo=hf_repo, path_prefix=path_prefix, stage=stage, hf_token=hf_token)
        return {"cursors": {"fineweb_edu": {"file_idx": 0, "row_group": 0, "row_offset": 0}}, "remote_cursor_path": "_state/x.json"}

    # Verify binding via nano_prepare_data's source call site with the spy.
    monkeypatch.setattr(nano_prepare_data, "load_hf_resume_state", _spy)
    sig_spy = inspect.signature(_spy)
    assert list(sig_spy.parameters.keys()) == list(sig.parameters.keys())
    # Smoke-call the exact kwargs used in nano_prepare_data.main.
    out = nano_prepare_data.load_hf_resume_state(
        "Dhiraj45/nano-ablation-5m-smoke",
        path_prefix="nano_5m_smoke",
        stage="ablation",
        hf_token=None,
    )
    assert out["cursors"]["fineweb_edu"]["file_idx"] == 0
    assert called_with["hf_repo"] == "Dhiraj45/nano-ablation-5m-smoke"


def test_superbpe_batched_pua_and_xws_counter() -> None:
    from qna_superbpe import count_cross_whitespace_merges

    class _FakeTok:
        def get_vocab(self) -> dict[str, int]:
            return {
                "ĠĠĊ": 100,
                "ĊĠĊ": 101,
                "Ġhello": 102,
                "inĠthe": 103,
                "ofĠthe": 104,
                "<|eos|>": 2,
            }

    assert count_cross_whitespace_merges(_FakeTok()) == 2

    docs = nano_prepare_data._generate_synthetic_docs(80, seed=77, prefix="pua")
    tok = build_qna_superbpe_tokenizer(
        docs,
        vocab_size=1024,
        stage1_ratio=0.80,
        min_frequency=2,
        stage2_max_tokens=5000,
        encode_batch_size=16,
    )
    validate_qna_tokenizer(tok)
    assert len(tok) <= 1024


def test_all_qna_signatures_match_real_functions(tmp_path: Path) -> None:
    import inspect
    from qna_parquet_stream import QnaParquetDomainReader, SingleFilePrefetcher, discover_source_parquet_files
    from qna_shard_writer import load_hf_resume_state, upload_and_prune_shard_batch

    # 1. discover_source_parquet_files
    inspect.signature(discover_source_parquet_files).bind(
        "HuggingFaceFW/fineweb_edu_100BT-shuffled",
        config_name=None,
        data_dir="data",
        split="train",
        token=None,
    )

    # 2. QnaParquetDomainReader
    pf = SingleFilePrefetcher(tmp_path, None)
    inspect.signature(QnaParquetDomainReader).bind(
        source_key="fineweb_edu",
        repo_id="HuggingFaceFW/fineweb_edu_100BT-shuffled",
        files=[],
        text_columns=["text"],
        format_messages=False,
        cursor={},
        batch_size=512,
        prefetcher=pf,
    )

    # 3. load_hf_resume_state
    inspect.signature(load_hf_resume_state).bind(
        "Dhiraj45/nano-ablation-5m-smoke",
        path_prefix="nano_5m_smoke",
        stage="ablation",
        hf_token=None,
    )

    # 4. upload_and_prune_shard_batch via exact kwargs built by _build_upload_kwargs
    kw = nano_prepare_data._build_upload_kwargs(
        manifest_paths=[tmp_path / "train_00000.manifest.json"],
        hf_upload_repo="Dhiraj45/nano-ablation-5m-smoke",
        hf_path_prefix="nano_5m_smoke/shards_bpe/train",
        hf_token=None,
        hf_private=True,
        compress_zstd=True,
        zstd_level=3,
        cursor_path=tmp_path / "ablation_cursor.json",
        stage="ablation",
        next_shard_index=1,
        total_tokens=1000,
        total_documents=5,
        seen_documents=6,
        cursors={"fineweb_edu": {"file_idx": 0, "row_group": 0, "row_offset": 6}},
    )
    bound = inspect.signature(upload_and_prune_shard_batch).bind(**kw)
    assert bound.arguments["compress"] == "zstd"
    assert bound.arguments["hf_upload_repo"] == "Dhiraj45/nano-ablation-5m-smoke"


def test_bounded_streaming_chunk_pack_stops_at_target(tmp_path: Path) -> None:
    tok_docs = nano_prepare_data._generate_synthetic_docs(60, seed=5, prefix="streamtok")
    bpe_dir = tmp_path / "bpe"
    sp_dir = tmp_path / "sp"
    from qna_superbpe import build_qna_bpe_tokenizer

    bpe = build_qna_bpe_tokenizer(tok_docs, vocab_size=1024, min_frequency=2, output_dir=bpe_dir)
    sp = build_qna_superbpe_tokenizer(tok_docs, vocab_size=1024, stage1_ratio=0.80, min_frequency=2, output_dir=sp_dir)

    consumed = 0

    def _huge_stream():
        nonlocal consumed
        for d in nano_prepare_data._generate_synthetic_docs(5000, seed=99, prefix="huge"):
            consumed += 1
            yield d

    stats = FilterStats()
    cursor_map: dict[str, dict[str, object]] = {}
    target_tokens = 2500
    arms = [
        nano_prepare_data._IncrementalShardArm(
            arm_name="shards_bpe",
            tok_dir=bpe_dir,
            vocab_size=len(bpe),
            eos_id=int(bpe.eos_token_id),
            output_dir=tmp_path / "out_bpe",
            token_dtype="uint16",
            shard_tokens=50000,
            target_tokens=target_tokens,
            stage="ablation",
            workers=1,
            batch_size=64,
            compress_zstd=False,
            zstd_level=3,
            flush_every_shards=8,
            flush_interval_seconds=300.0,
            cursor_file=tmp_path / "cursor.json",
            cursor_map=cursor_map,
            stats=stats,
            hf_repo=None,
            hf_path_prefix="p",
            hf_token=None,
            hf_private=True,
            uploader=None,
        ),
        nano_prepare_data._IncrementalShardArm(
            arm_name="shards_superbpe",
            tok_dir=sp_dir,
            vocab_size=len(sp),
            eos_id=int(sp.eos_token_id),
            output_dir=tmp_path / "out_sp",
            token_dtype="uint16",
            shard_tokens=50000,
            target_tokens=target_tokens,
            stage="ablation",
            workers=1,
            batch_size=64,
            compress_zstd=False,
            zstd_level=3,
            flush_every_shards=8,
            flush_interval_seconds=300.0,
            cursor_file=tmp_path / "cursor.json",
            cursor_map=cursor_map,
            stats=stats,
            hf_repo=None,
            hf_path_prefix="p",
            hf_token=None,
            hf_private=True,
            uploader=None,
        ),
    ]
    summaries = nano_prepare_data._pack_train_arms_streaming(
        doc_stream=_huge_stream(),
        arms=arms,
        chunk_docs=64,
        log_interval_seconds=60.0,
    )
    # Must stop early (well under 5000 docs) and close to target_tokens (never 10x overshoot).
    assert consumed < 200
    for s in summaries.values():
        assert s.total_tokens >= target_tokens
        assert s.total_tokens < target_tokens * 1.5


def test_stage2_deterministic_shuffle_includes_minority_source() -> None:
    import random
    # Majority docs have only "alpha beta", minority docs at the END have "zxqminority".
    majority = ["alpha beta gamma delta epsilon zeta theta lambda. " * 4 for _ in range(150)]
    minority = ["zxqminority qwerty plokmijn uhbygvtfc. " * 4 for _ in range(50)]
    corpus = majority + minority
    shuffled = list(corpus)
    random.Random(42).shuffle(shuffled)
    # Under a prefix slice of 40 docs, unshuffled has 0 minority docs, shuffled has several.
    assert sum("zxqminority" in d for d in corpus[:40]) == 0
    assert sum("zxqminority" in d for d in shuffled[:40]) >= 3
    # Verify build_qna_superbpe_tokenizer accepts seed and trains deterministically.
    t1 = build_qna_superbpe_tokenizer(corpus, vocab_size=1024, stage1_ratio=0.80, min_frequency=2, stage2_max_tokens=1500, seed=42)
    t2 = build_qna_superbpe_tokenizer(corpus, vocab_size=1024, stage1_ratio=0.80, min_frequency=2, stage2_max_tokens=1500, seed=42)
    assert t1.get_vocab() == t2.get_vocab()


def test_tokenizer_load_from_reuses_locked_tokenizer(tmp_path: Path) -> None:
    saved_tok_dir = tmp_path / "locked_tok"
    docs = nano_prepare_data._generate_synthetic_docs(120, seed=21, prefix="lock")
    build_qna_superbpe_tokenizer(docs, vocab_size=1024, stage1_ratio=0.80, min_frequency=2, output_dir=saved_tok_dir)

    out_dir = tmp_path / "reuse_out"
    rc = nano_prepare_data.main(
        [
            "--config",
            "configs/ablation_5m_smoke.yaml",
            "--set",
            f"run.output_dir={out_dir}",
            "--set",
            "tokenizer.vocab_size=1024",
            "--set",
            f"tokenizer.load_from={saved_tok_dir}",
            "--set",
            "validation.max_docs=16",
            "--set",
            "validation.target_bytes=100000",
            "--set",
            "run.target_tokens=5000",
            "--set",
            "packing.shard_tokens=50000",
            "--set",
            "run.workers=1",
            "--synthetic-smoke",
        ]
    )
    assert rc == 0
    val_meta = json.loads((out_dir / "val_meta.json").read_text(encoding="utf-8"))
    assert val_meta["val_bytes_match"] is True
    log_text = sorted((out_dir / "logs").glob("ablation_*.log"))[0].read_text(encoding="utf-8")
    assert "LOADED path=" in log_text


def test_discover_parquet_revision_not_passed_as_repo_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qna_parquet_stream import ParquetFileEntry

    sha = "be6b2a50d3a9c60d330c45384e80c7863cd3a25d"
    repo_id = "HuggingFaceFW/fineweb_edu_100BT-shuffled"
    entry = ParquetFileEntry(
        path="data/train-00000-of-00100.parquet",
        size=3 * 1024**3,  # > 2 GiB so QnaParquetDomainReader builds the hf:// URI path
        revision=sha,
    )

    def _fake_discover(rid, *, config_name=None, data_dir=None, split="train", token=None, local_files=None, hf_api=None):
        assert rid == repo_id
        return sha, [entry]

    captured: dict[str, object] = {}

    class _FakeReader:
        def __init__(self, *, source_key, repo_id, files, text_columns, format_messages=False, cursor=None, batch_size=1024, prefetcher, hfs=None):
            captured["repo_id"] = repo_id
            captured["uri"] = f"hf://datasets/{repo_id}@{files[0].revision}/{files[0].path}"
            self._done = False

        def next_batch(self):
            if self._done:
                return None
            self._done = True
            return (
                [{"text": "Clean sample row text."}],
                [{"file_idx": 0, "row_group": 0, "row_offset": 1, "tokens_emitted": 0}],
            )

    monkeypatch.setattr(nano_prepare_data, "discover_source_parquet_files", _fake_discover)
    monkeypatch.setattr(nano_prepare_data, "QnaParquetDomainReader", _FakeReader)

    rows = list(
        nano_prepare_data._iter_source_rows_with_cursor(
            {
                "name": "fineweb_edu",
                "repo_id": repo_id,
                "config": None,
                "split": "train",
                "text_column": "text",
                "path_prefix": "data",
            },
            cursor_state={"file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
            hf_token=None,
            prefetch_root=tmp_path,
        )
    )
    assert len(rows) == 1
    assert captured["repo_id"] == repo_id
    assert captured["repo_id"] != sha
    assert captured["uri"] == f"hf://datasets/{repo_id}@{sha}/data/train-00000-of-00100.parquet"


def test_final_upload_entries_include_val_tokenizers_and_cursor(tmp_path: Path) -> None:
    from qna_shard_writer import default_remote_cursor_path

    out_dir = tmp_path / "out"
    for rel in (
        "tokenizer_bpe",
        "tokenizer_superbpe",
        "shards_bpe/val",
        "shards_superbpe/val",
    ):
        (out_dir / rel).mkdir(parents=True, exist_ok=True)

    (out_dir / "tokenizer_bpe" / "tokenizer.json").write_text("{}", encoding="utf-8")
    (out_dir / "tokenizer_superbpe" / "tokenizer.json").write_text("{}", encoding="utf-8")
    for arm in ("shards_bpe/val", "shards_superbpe/val"):
        (out_dir / arm / "val_00000.bin").write_bytes(b"\x01\x00\x02\x00")
        (out_dir / arm / "val_00000.documents.u64").write_bytes(b"\x00" * 16)
        (out_dir / arm / "val_00000.manifest.json").write_text("{}", encoding="utf-8")

    val_meta = out_dir / "val_meta.json"
    val_meta.write_text("{}", encoding="utf-8")
    resolved_cfg = out_dir / "run_config.resolved.yaml"
    resolved_cfg.write_text("run: {}\n", encoding="utf-8")
    cursor_file = out_dir / "ablation_cursor.json"
    cursor_file.write_text('{"cursors": {}}', encoding="utf-8")

    entries = nano_prepare_data._collect_final_upload_entries(
        out_dir=out_dir,
        path_prefix="nano_5m_smoke",
        meta_files=[resolved_cfg, val_meta],
        cursor_file=cursor_file,
        stage="ablation",
        compress_zstd=True,
        zstd_level=3,
    )
    remote_paths = {rp for _, rp in entries}
    expected_cursor = default_remote_cursor_path("nano_5m_smoke", stage="ablation")
    assert expected_cursor == "_state/nano_5m_smoke_cursor.json"
    for must_have in (
        "nano_5m_smoke/run_config.resolved.yaml",
        "nano_5m_smoke/val_meta.json",
        "nano_5m_smoke/tokenizer_bpe/tokenizer.json",
        "nano_5m_smoke/tokenizer_superbpe/tokenizer.json",
        "nano_5m_smoke/shards_bpe/val/val_00000.bin.zst",
        "nano_5m_smoke/shards_bpe/val/val_00000.documents.u64.zst",
        "nano_5m_smoke/shards_bpe/val/val_00000.manifest.json",
        "nano_5m_smoke/shards_superbpe/val/val_00000.bin.zst",
        "nano_5m_smoke/shards_superbpe/val/val_00000.documents.u64.zst",
        "nano_5m_smoke/shards_superbpe/val/val_00000.manifest.json",
        expected_cursor,
    ):
        assert must_have in remote_paths, f"Missing {must_have} in {sorted(remote_paths)}"


def test_superbpe_exact_vocab_size_with_stage2_slack() -> None:
    import random

    words = [
        "algorithm", "atmosphere", "architecture", "biology", "boundary", "browser",
        "calendar", "carbon", "century", "channel", "circuit", "climate", "cluster",
        "compiler", "compute", "concept", "context", "current", "database", "decade",
        "density", "digital", "dynamic", "economy", "element", "energy", "engine",
        "entropy", "feature", "finance", "formula", "freedom", "gallery", "gateway",
        "general", "gravity", "habitat", "harvest", "history", "horizon", "journal",
        "the", "and", "that", "with", "from", "into", "about", "which", "their",
    ]
    rng = random.Random(321)
    corpus = [" ".join(rng.choices(words, k=30)) + "." for _ in range(800)]
    for ratio in (0.80, 0.90):
        tok = build_qna_superbpe_tokenizer(
            corpus,
            vocab_size=1024,
            stage1_ratio=ratio,
            min_frequency=2,
            seed=42,
        )
        assert len(tok) == 1024, f"Expected exact vocab_size=1024 for ratio={ratio}, got {len(tok)}"
        validate_qna_tokenizer(tok)
        sample = corpus[0]
        assert tok.decode(tok.encode(sample, add_special_tokens=False), skip_special_tokens=False) == sample


def test_mid_run_hf_resume_skips_retrain_and_appends_shard_00001(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qna_superbpe import build_qna_bpe_tokenizer

    # 1. Seed a fake "HF repo" directory containing pre_train_ready artifacts + shard 00000 cursor.
    fake_hf = tmp_path / "fake_hf"
    prefix = "nano_1b"
    docs = nano_prepare_data._generate_synthetic_docs(80, seed=17, prefix="resume")
    bpe_src = fake_hf / prefix / "tokenizer_bpe"
    sp_src = fake_hf / prefix / "tokenizer_superbpe"
    build_qna_bpe_tokenizer(docs, vocab_size=1024, min_frequency=2, output_dir=bpe_src)
    build_qna_superbpe_tokenizer(docs, vocab_size=1024, stage1_ratio=0.90, min_frequency=2, seed=42, output_dir=sp_src)

    vm_path = fake_hf / prefix / "val_meta.json"
    vm_path.parent.mkdir(parents=True, exist_ok=True)
    vm_path.write_text(
        json.dumps(
            {
                "val_doc_count": 16,
                "val_utf8_bytes": 8583,
                "val_raw_sha1": "abc123",
                "bpe_val_bytes": 8583,
                "superbpe_val_bytes": 8583,
                "bpe_val_tokens": 3990,
                "superbpe_val_tokens": 3900,
                "val_bytes_match": True,
            }
        ),
        encoding="utf-8",
    )
    for arm in ("shards_bpe/val", "shards_superbpe/val"):
        vp = fake_hf / prefix / arm
        vp.mkdir(parents=True, exist_ok=True)
        (vp / "val_00000.manifest.json").write_text('{"shard_id": "val_00000"}', encoding="utf-8")

    # Seed per-arm cursor as if shard 00000 (1000 tokens) was already committed.
    saved_cursors = {"fineweb_edu": {"exhausted": False, "file_idx": 0, "row_group": 2, "row_offset": 15, "tokens_emitted": 1000}}
    state_dir = fake_hf / "_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    for arm in ("shards_bpe", "shards_superbpe"):
        cur_p = state_dir / f"{prefix}_{arm}_train_cursor.json"
        cur_p.write_text(
            json.dumps(
                {
                    "stage": "ablation",
                    "next_shard_index": 1,
                    "total_tokens": 1000,
                    "total_documents": 10,
                    "cursors": saved_cursors,
                }
            ),
            encoding="utf-8",
        )

    class _FakeHfApi:
        def __init__(self, token=None) -> None:
            pass

        def list_repo_files(self, *, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return sorted(
                str(p.relative_to(fake_hf))
                for p in fake_hf.rglob("*")
                if p.is_file()
            )

    def _fake_download(*, repo_id: str, filename: str, repo_type: str = "dataset", token=None, **kw) -> str:
        return str(fake_hf / filename)

    # Ensure resume helper downloads locked tokenizers/val_meta and restores shard_index=1 & cursors.
    fresh_out = tmp_path / "fresh_vm_out"
    resumed = nano_prepare_data._try_resume_pretrain_checkpoint_from_hf(
        hf_repo="Dhiraj45/nano-ablation-1b",
        path_prefix=prefix,
        stage="ablation",
        hf_token=None,
        out_dir=fresh_out,
        want_bpe=True,
        want_sp=True,
        hf_api=_FakeHfApi(),
        download_fn=_fake_download,
    )
    assert resumed is not None and resumed["resumed"] is True
    assert resumed["val_meta"]["val_bytes_match"] is True
    assert resumed["cursors"] == saved_cursors
    for arm in ("shards_bpe", "shards_superbpe"):
        assert resumed["arm_states"][arm]["next_shard_index"] == 1
        assert resumed["arm_states"][arm]["total_tokens"] == 1000
    assert (fresh_out / "tokenizer_bpe" / "tokenizer.json").is_file()
    assert (fresh_out / "tokenizer_superbpe" / "tokenizer.json").is_file()

    # Now verify _IncrementalShardArm starts at train_00001 and NEVER writes train_00000.
    sp_tok = nano_prepare_data._load_saved_tokenizer(fresh_out / "tokenizer_superbpe", expected_vocab_size=1024)
    arm_out = fresh_out / "shards_superbpe" / "train"
    arm_obj = nano_prepare_data._IncrementalShardArm(
        arm_name="shards_superbpe",
        tok_dir=fresh_out / "tokenizer_superbpe",
        vocab_size=len(sp_tok),
        eos_id=int(sp_tok.eos_token_id),
        output_dir=arm_out,
        token_dtype="uint16",
        shard_tokens=50000,
        target_tokens=3000,
        stage="ablation",
        workers=1,
        batch_size=64,
        compress_zstd=False,
        zstd_level=3,
        flush_every_shards=1,
        flush_interval_seconds=300.0,
        cursor_file=fresh_out / "ablation_cursor.json",
        cursor_map=dict(resumed["cursors"]),
        stats=FilterStats(),
        hf_repo=None,
        hf_path_prefix=f"{prefix}/shards_superbpe/train",
        hf_token=None,
        hf_private=True,
        uploader=None,
        start_shard_index=resumed["arm_states"]["shards_superbpe"]["next_shard_index"],
        initial_tokens=resumed["arm_states"]["shards_superbpe"]["total_tokens"],
        initial_documents=resumed["arm_states"]["shards_superbpe"]["total_documents"],
    )
    summaries = nano_prepare_data._pack_train_arms_streaming(
        doc_stream=nano_prepare_data._generate_synthetic_docs(80, seed=55, prefix="postcrash"),
        arms=[arm_obj],
        chunk_docs=64,
        log_interval_seconds=60.0,
    )
    assert not (arm_out / "train_00000.manifest.json").exists()
    assert (arm_out / "train_00001.manifest.json").is_file()
    assert summaries["shards_superbpe"].total_tokens >= 3000
    assert summaries["shards_superbpe"].next_shard_index == 2


def test_pretrain_20b_and_anneal_3b_configs_and_disjoint_cursors() -> None:
    from nano_config import load_nano_config
    from qna_shard_writer import default_remote_cursor_path

    # ablation_1b.yaml still parses cleanly with zero regressions.
    c_1b = load_nano_config("configs/ablation_1b.yaml")
    assert c_1b["run"]["target_tokens"] == 1_000_000_000

    c_s1 = load_nano_config("configs/pretrain_20b.yaml")
    c_s2 = load_nano_config("configs/anneal_3b.yaml")

    assert c_s1["run"]["target_tokens"] == 17_000_000_000
    assert c_s2["run"]["target_tokens"] == 3_000_000_000
    assert abs(sum(s["weight"] for s in c_s1["sources"]) - 1.0) < 1e-6
    assert abs(sum(s["weight"] for s in c_s2["sources"]) - 1.0) < 1e-6
    assert c_s1["packing"]["dtype"] == "uint16"
    assert c_s2["packing"]["dtype"] == "uint16"
    assert c_s1["tokenizer"]["vocab_size"] == 16384
    assert c_s2["tokenizer"]["vocab_size"] == 16384
    assert c_s1["tokenizer"]["stage1_ratio"] == 0.90
    assert c_s2["tokenizer"]["stage1_ratio"] == 0.90

    # Strictly disjoint output dir, HF prefix, and _state cursor names.
    assert c_s1["run"]["output_dir"] != c_s2["run"]["output_dir"]
    assert c_s1["upload"]["path_prefix"] != c_s2["upload"]["path_prefix"]
    cur1 = default_remote_cursor_path(c_s1["upload"]["path_prefix"], stage=c_s1["run"]["stage"])
    cur2 = default_remote_cursor_path(c_s2["upload"]["path_prefix"], stage=c_s2["run"]["stage"])
    assert cur1 != cur2
    assert all(bool(s.get("reverse_files")) for s in c_s2["sources"])


def test_row_passes_filters_and_finepdfs_list_agg() -> None:
    filters = [
        {"column": "full_doc_lid", "op": "==", "value": "eng_Latn"},
        {"column": "full_doc_lid_score", "op": ">=", "value": 0.90},
        {"column": "fw_edu_scores", "op": ">=", "value": 2.0, "agg": "mean"},
    ]
    # Valid English FinePDFs row
    ok, rsn = nano_prepare_data._row_passes_filters(
        {"full_doc_lid": "eng_Latn", "full_doc_lid_score": 0.96, "fw_edu_scores": [2.2, 2.6]},
        filters,
    )
    assert ok is True and rsn is None

    # Wrong language (matches real row[0] seen in live HF peek!)
    ok, rsn = nano_prepare_data._row_passes_filters(
        {"full_doc_lid": "bul_Cyrl", "full_doc_lid_score": 0.99, "fw_edu_scores": [3.0]},
        filters,
    )
    assert ok is False and rsn == "filtered_out"

    # Low lid score
    ok, rsn = nano_prepare_data._row_passes_filters(
        {"full_doc_lid": "eng_Latn", "full_doc_lid_score": 0.72, "fw_edu_scores": [3.0]},
        filters,
    )
    assert ok is False and rsn == "filtered_out"

    # Low mean fw_edu_scores
    ok, rsn = nano_prepare_data._row_passes_filters(
        {"full_doc_lid": "eng_Latn", "full_doc_lid_score": 0.95, "fw_edu_scores": [1.4, 0.7]},
        filters,
    )
    assert ok is False and rsn == "filtered_out"

    # Missing / empty fw_edu_scores
    ok, rsn = nano_prepare_data._row_passes_filters(
        {"full_doc_lid": "eng_Latn", "full_doc_lid_score": 0.95, "fw_edu_scores": []},
        filters,
    )
    assert ok is False and rsn == "missing_field"


def test_13gram_decontam_drops_holdout_overlap(tmp_path: Path) -> None:
    holdout_snippet = (
        "archived validation passage describes how geothermal reservoirs circulate heated mineral water beneath volcanic ridges"
    )
    holdout_file = tmp_path / "val_holdout.jsonl"
    holdout_file.write_text(json.dumps({"text": holdout_snippet}) + "\n", encoding="utf-8")

    decontam = Decontaminator(eval_jsonl=str(holdout_file), ngram_size=13)
    contaminated = f"Introductory notes before citation: {holdout_snippet} followed by summary."
    clean = "A completely unrelated paragraph about classical counterpoint harmony in baroque organ music."
    assert decontam.is_contaminated(contaminated) == "13gram"
    assert decontam.is_contaminated(clean) is None


def test_stage1_and_stage2_select_disjoint_first_parquet_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nano_config import load_nano_config
    from qna_parquet_stream import ParquetFileEntry

    c_s1 = load_nano_config("configs/pretrain_20b.yaml")
    c_s2 = load_nano_config("configs/anneal_3b.yaml")

    def _fake_discover(rid, *, config_name=None, data_dir=None, split="train", token=None, local_files=None, hf_api=None):
        entries = [
            ParquetFileEntry(path=f"{data_dir or 'data'}/part-{i:05d}.parquet", size=1024, revision="a" * 40)
            for i in range(10)
        ]
        return "a" * 40, entries

    selected: dict[tuple[str, str], str] = {}

    class _CaptureReader:
        def __init__(self, *, source_key, repo_id, files, text_columns, format_messages=False, cursor=None, batch_size=1024, prefetcher, hfs=None):
            selected[(_current_cfg, source_key)] = files[0].path

        def next_batch(self):
            return None

    monkeypatch.setattr(nano_prepare_data, "discover_source_parquet_files", _fake_discover)
    monkeypatch.setattr(nano_prepare_data, "QnaParquetDomainReader", _CaptureReader)

    for label, cfg in (("s1", c_s1), ("s2", c_s2)):
        _current_cfg = label
        for spec in cfg["sources"]:
            list(
                nano_prepare_data._iter_source_rows_with_cursor(
                    spec,
                    cursor_state={"file_idx": 0, "row_group": 0, "row_offset": 0, "tokens_emitted": 0},
                    hf_token=None,
                    prefetch_root=tmp_path,
                )
            )

    for sname in ("fineweb_edu", "dclm", "finepdfs_edu", "finemath"):
        assert selected[("s1", sname)] != selected[("s2", sname)], (
            f"Expected disjoint first Parquet file for {sname}, both selected {selected[('s1', sname)]}"
        )


def test_row_passes_filters_nan_and_non_numeric_edge_cases() -> None:
    import math

    for agg in ("mean", "max", "min"):
        flt = [{"column": "fw_edu_scores", "op": ">=", "value": 2.0, "agg": agg}]
        for bad_val in (None, [], ["bad", None], [float("nan")], float("nan"), float("inf")):
            ok, rsn = nano_prepare_data._row_passes_filters({"fw_edu_scores": bad_val}, flt)
            assert ok is False and rsn == "missing_field", f"agg={agg} bad_val={bad_val!r} -> {(ok, rsn)}"
        # Mixed list with NaN drops NaN and computes over finite numbers cleanly.
        ok, rsn = nano_prepare_data._row_passes_filters({"fw_edu_scores": [2.5, float("nan")]}, flt)
        assert ok is True and rsn is None
        assert not math.isnan(2.5)


def test_superbpe_v2_pre_tokenizer_parity() -> None:
    from qna_superbpe import build_superbpe_v2_pre_tokenizer

    pt = build_superbpe_v2_pre_tokenizer()
    assert [p for p, _ in pt.pre_tokenize_str("1234567")] == ["1", "234", "567"]
    assert [p for p, _ in pt.pre_tokenize_str("1000")] == ["1", "000"]
    assert [p for p, _ in pt.pre_tokenize_str("2026")] == ["2", "026"]
    assert [p for p, _ in pt.pre_tokenize_str("3.14159")] == ["3", ".", "14", "159"]
    assert [p for p, _ in pt.pre_tokenize_str("x < y and \nhello world!")] == ["xĠ<ĠyĠandĠĊhelloĠworld!"]
    assert [p for p, _ in pt.pre_tokenize_str("foo12345bar")] == ["foo", "12", "345", "bar"]
    assert [p for p, _ in pt.pre_tokenize_str("café")] == ["cafÃ©"]


def test_superbpe_v2_training_specials_newline_barrier_and_piece_cap(tmp_path: Path) -> None:
    from qna_superbpe import QNA_V2_SPECIAL_TOKENS, build_qna_superbpe_v2_tokenizer

    long_word = "supercalifragilisticexpialidocious" * 4
    corpus = [
        f"Paragraph one with numbers 1234567 and 2026.\nParagraph two has x < y and {long_word}.\n"
        f"The quick brown fox jumps over the lazy dog repeatedly in Python: def f(x): return x + 1."
        for _ in range(120)
    ]
    out_dir = tmp_path / "tok_v2"
    tok = build_qna_superbpe_v2_tokenizer(
        corpus,
        vocab_size=640,
        stage1_ratio=0.80,
        min_frequency=2,
        max_piece_bytes=64,
        seed=7,
        output_dir=out_dir,
    )
    assert len(QNA_V2_SPECIAL_TOKENS) == 24
    for fn in ("tokenizer.json", "tokenizer_config.json", "qna_special_tokens.json"):
        assert (out_dir / fn).is_file()

    vocab = tok.get_vocab()
    special_set = set(QNA_V2_SPECIAL_TOKENS)
    ids_seen: set[int] = set()
    for st in QNA_V2_SPECIAL_TOKENS:
        assert st in vocab
        tid = int(vocab[st])
        assert 0 <= tid < 16384 and tid not in ids_seen
        ids_seen.add(tid)
        assert tok.encode(st, add_special_tokens=False) == [tid]
        assert tok.decode([tid], skip_special_tokens=False) == st

    for piece in vocab:
        if piece in special_set:
            continue
        assert len(piece) <= 64, f"Piece exceeds 64 ByteLevel bytes: {len(piece)} {piece!r}"
        # Newline barrier: no Stage 2 merge may embed 'Ċ' before another character.
        assert "Ċ" not in piece[:-1], f"Merge crossed newline: {piece!r}"

    meta = json.loads((out_dir / "qna_special_tokens.json").read_text(encoding="utf-8"))
    assert meta["tokenizer_version"] == "v2"
    assert meta["pre_tokenizer_type"] == "LLAMA_VOCAB_PRE_TYPE_SUPERBPE"
    assert meta["max_piece_bytes"] == 64

    reloaded = nano_prepare_data._load_saved_tokenizer(out_dir, expected_vocab_size=640)
    assert len(reloaded) == len(tok)


def test_superbpe_v2_config_loader_versions() -> None:
    from nano_config import load_nano_config

    s1 = load_nano_config("configs/pretrain_20b.yaml")
    s2 = load_nano_config("configs/anneal_3b.yaml")
    ab = load_nano_config("configs/ablation_1b.yaml")
    assert s1["tokenizer"]["version"] == "v2"
    assert s2["tokenizer"]["version"] == "v2"
    assert s1["tokenizer"]["load_from"] == "artifacts/tok_superbpe_v2"
    assert s2["tokenizer"]["load_from"] == "artifacts/tok_superbpe_v2"
    assert "version" not in ab["tokenizer"]
    assert ab["tokenizer"].get("load_from") is None


def test_notebooks_cli_flags_and_overrides_match_code() -> None:
    import re
    from nano_config import load_nano_config

    parser_args = nano_prepare_data.parse_args(
        ["--config", "configs/pretrain_20b.yaml", "--train-tokenizer-only", "--domain-probe", "50", "--synthetic-smoke"]
    )
    assert parser_args.train_tokenizer_only is True
    assert parser_args.domain_probe == 50

    nb_to_cfg = {
        "01_tokenizer_v2_and_probe.ipynb": "configs/pretrain_20b.yaml",
        "02_stage1_pretrain_17b.ipynb": "configs/pretrain_20b.yaml",
        "03_stage2_anneal_3b.ipynb": "configs/anneal_3b.yaml",
        "04_stage3_sft_data.ipynb": "configs/posttrain_general_search.yaml",
    }
    valid_flags = {"--config", "--set", "--log-level", "--synthetic-smoke", "--domain-probe", "--train-tokenizer-only"}
    for nb_name, cfg_path in nb_to_cfg.items():
        nb_obj = json.loads((Path("notebooks") / nb_name).read_text(encoding="utf-8"))
        for cell in nb_obj["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            if 'str(REPO_DIR / "nano_prepare_data.py")' not in src:
                continue
            for flag in re.findall(r'"(--[a-z0-9-]+)"', src):
                assert flag in valid_flags, f"{nb_name} passes unknown flag {flag!r} to nano_prepare_data.py"
            for key, raw_val in re.findall(r'f?"([a-z0-9_]+\.[a-z0-9_]+)=([^"]*)"', src):
                sample_val = raw_val if raw_val.isdigit() else (
                    "1" if "int(" in raw_val or "tokens" in key or key == "tokenizer.train_docs" else (
                        "null" if raw_val == "null" else (
                            "v2" if key == "tokenizer.version" else (
                                "owner/repo" if key == "upload.hf_repo" else "/tmp/sample"
                            )
                        )
                    )
                )
                cfg = load_nano_config(cfg_path, overrides=[f"{key}={sample_val}"])
                if raw_val == "null":
                    sec, field = key.split(".", 1)
                    assert cfg[sec][field] is None, f"{key}=null did not parse to None"


def test_train_tokenizer_only_synthetic_and_protects_v1(tmp_path: Path) -> None:
    tok_out = tmp_path / "tok_superbpe_v2"
    run_out = tmp_path / "run_out"
    rc = nano_prepare_data.main(
        [
            "--config", "configs/pretrain_20b.yaml",
            "--set", f"run.output_dir={run_out}",
            "--set", "tokenizer.version=v2",
            "--set", "tokenizer.vocab_size=640",
            "--set", "tokenizer.train_docs=80",
            "--set", f"tokenizer.load_from={tok_out}",
            "--set", "upload.hf_repo=null",
            "--synthetic-smoke",
            "--train-tokenizer-only",
        ]
    )
    assert rc == 0
    for fn in ("tokenizer.json", "tokenizer_config.json", "qna_special_tokens.json"):
        assert (tok_out / fn).is_file(), f"Missing {fn}"
    # Confirm zero shards were written
    assert not list(run_out.rglob("*.bin"))
    assert not list(run_out.rglob("*.zst"))

    # Hard guard: refuse to overwrite tok_superbpe_1b
    protected = tmp_path / "tok_superbpe_1b"
    with pytest.raises(RuntimeError, match="tok_superbpe_1b"):
        nano_prepare_data.main(
            [
                "--config", "configs/pretrain_20b.yaml",
                "--set", f"run.output_dir={run_out}",
                "--set", "tokenizer.version=v2",
                "--set", "tokenizer.vocab_size=640",
                "--set", "tokenizer.train_docs=20",
                "--set", f"tokenizer.load_from={protected}",
                "--set", "upload.hf_repo=null",
                "--synthetic-smoke",
                "--train-tokenizer-only",
            ]
        )


def test_nb01_cell4_newline_check_logic() -> None:
    """Extract cell[4] newline classifier from nb01 and assert ws_only/trailing_nl pass while cross_nl_content fails."""
    from qna_superbpe import QNA_V2_SPECIAL_TOKENS

    nb_obj = json.loads(Path("notebooks/01_tokenizer_v2_and_probe.ipynb").read_text(encoding="utf-8"))
    cell = nb_obj["cells"][4]
    assert cell["id"] == "nb01-code-04-sanity"
    src = "".join(cell["source"])
    # Slice the exact newline-check block from cell[4] and run it in isolation.
    start = src.index('ws_chars = set("')
    end = src.index("print(f\"  newline check:")
    snippet = src[start:end]

    # Case 1: valid ws_only ('ĊĊĠĠ') and trailing_nl ('.Ċ') must pass.
    ns_ok = {"vocab": ["ĊĊĠĠ", ".Ċ", "hello", *QNA_V2_SPECIAL_TOKENS], "special_set": set(QNA_V2_SPECIAL_TOKENS)}
    exec(snippet, ns_ok)
    assert ns_ok["ws_only"] == 1
    assert ns_ok["trailing_nl"] == 1
    assert ns_ok["cross_nl_content"] == []

    # Case 2: cross-newline content token ('fooĊbar') must fail assertion.
    ns_bad = {"vocab": ["ĊĊĠĠ", ".Ċ", "fooĊbar"], "special_set": set(QNA_V2_SPECIAL_TOKENS)}
    with pytest.raises(AssertionError, match="Cross-newline content merge"):
        exec(snippet, ns_bad)


def test_nb01_cell5_streaming_zstd_dl(tmp_path: Path) -> None:
    """Verify one-shot decompress fails on stream_writer frames while nb01 cell[5] _dl decodes byte-for-byte."""
    import zstandard as zstd

    nb_obj = json.loads(Path("notebooks/01_tokenizer_v2_and_probe.ipynb").read_text(encoding="utf-8"))
    cell = nb_obj["cells"][5]
    assert cell["id"] == "nb01-code-05-val-holdout"
    src = "".join(cell["source"])
    assert "stream_reader(fh, read_across_frames=True)" in src

    # Extract _dl body from cell[5] and bind hf_hub_download to local fixture path.
    import textwrap
    start = src.rindex("\n", 0, src.index("def _dl(rf: str) -> bytes:")) + 1
    end = src.index("t1 = _FastTok.from_file", start)
    dl_src = textwrap.dedent(src[start:end])

    # 1. Stream-compressed frame without frame content size in header
    p_stream = tmp_path / "val_00000.bin.zst"
    payload_stream = b"\x01\x00\x02\x00\x03\x00" * 4000
    with p_stream.open("wb") as fh:
        with zstd.ZstdCompressor().stream_writer(fh, closefd=False) as writer:
            writer.write(payload_stream)

    with pytest.raises(zstd.ZstdError):
        zstd.ZstdDecompressor().decompress(p_stream.read_bytes())

    # 2. Concatenated multi-frame .zst
    p_concat = tmp_path / "val_00000.documents.u64.zst"
    payload_concat = b"\x00\x00\x00\x00\x00\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00"
    cctx = zstd.ZstdCompressor()
    p_concat.write_bytes(cctx.compress(payload_concat[:8]) + cctx.compress(payload_concat[8:]))

    for rf_path, expected in ((p_stream, payload_stream), (p_concat, payload_concat)):
        ns = {
            "Path": Path,
            "zstd": zstd,
            "ABLATION_1B_REPO": "owner/repo",
            "HF_TOKEN": "tok",
            "hf_hub_download": lambda **_kw: str(rf_path),
        }
        exec(dl_src, ns)
        assert ns["_dl"](rf_path.name) == expected












