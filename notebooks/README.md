# DataClean — Numbered Pipeline Notebooks

Direct **Run-All**, Colab- and Kaggle-ready Jupyter notebooks in exact execution order, backed by shared helpers in [`nb_utils.py`](nb_utils.py). **Zero editable toggle flags or setup edits required.**

## Storage & Resume Policy (HF-Only — No Local / No Drive)

- **HF-only persistence (no Google Drive, no persistent local storage):** Do not add or re-enable `USE_GOOGLE_DRIVE` or rely on Colab/Kaggle/VM local disks surviving disconnects.
- **Ephemeral scratch only:** Local disk (`/kaggle/temp`, `/tmp`, working scratch) holds only in-flight shards/files; verify upload on HF (remote path exists + matching byte size) before deleting local scratch copies.
- **Few-minute recovery & native resume:** Stage 1/2 flush every **`1` shard** (`--set packing.flush_every_shards=1 --set packing.flush_interval_seconds=180`). Always push `tokenizer_v2/` and `validation/` artifacts right after automated sanity gates pass, push `logs/<stage>.log` + stats JSONs in `try ... finally` on exit/interrupt/error, and treat HF's newest `_state/*_cursor.json` as the single source of truth on startup so a fresh VM resumes natively.
- **Dynamic HF discovery & secrets:** Derive namespace and all repo IDs from `HF_TOKEN` login (`whoami()["name"]`) — never hardcode usernames in notebook code, and never print, log, or commit `HF_TOKEN`, `GH_TOKEN`, or raw `whoami()` dicts. When `HF_TOKEN` is missing from env vars and Colab/Kaggle Secrets, `nb_utils.load_hf_token()` falls back to a hidden `getpass` prompt in interactive sessions (Colab, Jupyter, non-batch Kaggle, or TTY) and caches it in `os.environ["HF_TOKEN"]`.

## Execution Order (Direct Run All)

| # | Notebook | Direct Run-All Task | Worst-Case Loss on Crash | Open in Colab |
|---|---|---|---|---|
| 01 | `01_tokenizer_v2_and_probe.ipynb` | Idempotently create private Stage 1/2 repos, restore or train `tok_superbpe_v2` (`200k` docs), pass hard sanity gates (`cross_nl_content == 0`, `pua_hits == 0`, `max_piece_bytes <= 64`), auto-push `tokenizer_v2/` & `validation/`, run `--domain-probe 50` + 13-gram decontam check. | Artifacts auto-pushed & byte-verified right after gates pass. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/01_tokenizer_v2_and_probe.ipynb) |
| 02 | `02_stage1_pretrain_17b.ipynb` | Pack/resume Stage 1 (`configs/pretrain_20b.yaml`, `17B` / `170` shards) with every-1-shard HF flush & `.zst` purge. | **≤ 1 shard** (`100M` tok, ~2–6 min). | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/02_stage1_pretrain_17b.ipynb) |
| 03 | `03_stage2_anneal_3b.ipynb` | Check Stage 1 read-only, pack/resume Stage 2 (`configs/anneal_3b.yaml`, `3B` / `30` shards, `reverse_files: true`). | **≤ 1 shard** (`100M` tok, ~2–6 min). | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/03_stage2_anneal_3b.ipynb) |
| 04 | `04_stage3_sft_data.ipynb` | Prepare Stage 3 SFT JSONL (`configs/posttrain_general_search.yaml`) into derived `sft_repo`. | Small JSONL end-of-run commit (~1–5 min); logs/stats pushed in `finally`. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/04_stage3_sft_data.ipynb) |
| 05 | `05_verify_all_datasets.ipynb` | Read-only HF audit across all `nano-*` datasets: shards, `tokenizer_v2/`, `validation/`, manifests, stats, cursors, and uploaded `logs/`. | Read-only. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/05_verify_all_datasets.ipynb) |

## 1-Rerun Fresh-VM Resume Flow
1. Open the interrupted stage notebook (`02`, `03`, or `04`) on **any** fresh Colab or Kaggle CPU VM (with `HF_TOKEN` configured in Secrets or entered at the hidden `getpass` prompt).
2. Click **Run All** — the notebook force-reloads `nb_utils.py`, clears stale local cursors/scratch shards, pulls `tokenizer_v2/` + `val_holdout.jsonl` from HF, inspects the remote `_state/*_cursor.json`, and resumes natively from the exact next uncommitted shard.

## Exact HF Cursor Paths
- Stage 1: `_state/pretrain_20b_stage1_cursor.json`
- Stage 2: `_state/anneal_3b_cursor.json`
- Stage 3 SFT: `_state/nano_posttrain_cursor.json`

## Stages Without Committed YAML Configs Yet
- `nano_prepare_data.py` contains code branches for `run.stage: pref` (DPO) and `run.stage: rl` (RLVR), producing `pref/pref.jsonl` and `rl/rl_prompts.jsonl`, **but no committed YAML configs exist yet** under `configs/`.

## Legacy / Superseded Notebooks
- `notebooks/nano_prepare_20b.ipynb` is **legacy/superseded** by `01`–`05` above (kept intact for reference).
- `notebooks/colab_stream_pack.ipynb` and `notebooks/qna/*.ipynb` belong to the separate legacy `smol_*` / `qna_*` pipelines.
