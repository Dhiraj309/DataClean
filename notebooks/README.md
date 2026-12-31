# DataClean — Numbered Pipeline Notebooks

Colab- and Kaggle-ready Jupyter notebooks in exact execution order, backed by shared helpers in [`nb_utils.py`](nb_utils.py).
**Zero hardcoded HF usernames or tokens** — every dataset/model repo ID is derived dynamically from your authenticated `HF_TOKEN` (`whoami()["name"]` or optional `HF_NAMESPACE` override), and every mutating toggle defaults to `False` so "Run All" is safe.

## Execution Order

| # | Notebook | Config / CLI | Purpose | Open in Colab |
|---|---|---|---|---|
| 01 | `01_tokenizer_v2_and_probe.ipynb` | `configs/pretrain_20b.yaml` (`--train-tokenizer-only`, `--domain-probe 50`) | Train/restore `tok_superbpe_v2` (24 specials, `<=64`B cap, `LLAMA_VOCAB_PRE_TYPE_SUPERBPE`), check invariants, export `val_holdout.jsonl`, probe domains & 13-gram decontam, optionally back up to derived `stage1_repo`. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/01_tokenizer_v2_and_probe.ipynb) |
| 02 | `02_stage1_pretrain_17b.ipynb` | `configs/pretrain_20b.yaml` | Pack Stage 1 (`40/30/25/5`, `17B` tokens / `170` shards @ `100M`, optional `STAGE1_MAX_SHARDS` gate via `--set run.target_tokens=...`) with `_state/pretrain_20b_stage1_cursor.json` resume. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/02_stage1_pretrain_17b.ipynb) |
| 03 | `03_stage2_anneal_3b.ipynb` | `configs/anneal_3b.yaml` | Check Stage 1 read-only, restore `tokenizer_v2/` + `val_holdout.jsonl` + newer `_state/anneal_3b_cursor.json`, pack Stage 2 (`35/30/20/15`, `reverse_files: true`, `3B` / `30` shards). | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/03_stage2_anneal_3b.ipynb) |
| 04 | `04_stage3_sft_data.ipynb` | `configs/posttrain_general_search.yaml` | Prepare Stage 3 SFT JSONL (`Nemotron-SFT-Agentic-v4`, `When2Call`, `smoltalk2` `_no_think`) into derived `sft_repo`. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/04_stage3_sft_data.ipynb) |
| 05 | `05_verify_all_datasets.ipynb` | *(read-only HF audit)* | Strictly read-only verification of all `nano-*` datasets under `HF_NAMESPACE`: shard counts, `tokenizer_v2/`, `validation/`, manifests, `domain_stats.json`, `filter_stats.json`, and `_state/*_cursor.json`. | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/DataClean/blob/feat/nano-superbpe-pipeline/notebooks/05_verify_all_datasets.ipynb) |

## How HF Auto-Discovery Works
1. `nb_utils.load_hf_token()` reads `HF_TOKEN` from `os.environ` → Colab Secrets → Kaggle Secrets → interactive `getpass` (fails fast in non-interactive Kaggle batch mode).
2. `nb_utils.discover_hf_context()` calls `HfApi.whoami()` (extracting only safe fields: `name`, `orgs`, `token_role` — never printing raw auth/email dicts) and lists existing datasets/models under `HF_NAMESPACE`.
3. Canonical stage repos are derived as `<namespace>/nano-pretrain-20b-stage1`, `<namespace>/nano-anneal-3b`, and `<namespace>/nano-posttrain-general-search`, and passed to `nano_prepare_data.py` via `--set upload.hf_repo=<derived_repo>`.
4. `nb_utils.restore_cursor_if_newer()` compares local vs. remote `(next_shard_index, total_tokens)` so a fresh Colab/Kaggle VM always resumes from the newest committed HF state.

## Kaggle Notes
- Add `HF_TOKEN` under **Add-ons → Secrets** and enable notebook access before running.
- `nb_utils.setup_paths_and_report()` routes `HF_HOME` / `HF_HUB_CACHE` to the largest scratch mount (`/kaggle/temp` or `/tmp`) while keeping `artifacts/`, `_state/`, and `logs/` under `/kaggle/working/DataClean_state`.
- Because `/kaggle/working` has a tight quota and resets between sessions unless committed, keep HF backups/uploads enabled during Stage 1/2 runs so any new session resumes cleanly.

## Stages Without Committed YAML Configs Yet
- `nano_prepare_data.py` contains code branches for `run.stage: pref` (DPO) and `run.stage: rl` (RLVR), producing `pref/pref.jsonl` and `rl/rl_prompts.jsonl`, **but no committed YAML configs exist yet** under `configs/`. Once YAMLs are added, matching `05_stage4_dpo_data.ipynb` / `06_stage5_rlvr_data.ipynb` notebooks can be added.

## Legacy / Superseded Notebooks
- `notebooks/nano_prepare_20b.ipynb` is **legacy/superseded** by `01`–`05` above (kept intact for reference).
- `notebooks/colab_stream_pack.ipynb` and `notebooks/qna/*.ipynb` belong to the separate legacy `smol_*` / `qna_*` pipelines.
