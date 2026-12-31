"""Shared Colab/Kaggle/local helpers for DataClean's numbered stage notebooks.

Zero hardcoded Hugging Face usernames or secrets. All repo IDs are derived
dynamically from the authenticated ``HF_TOKEN`` (``whoami()["name"]`` or an
explicit ``namespace`` override).
"""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence


def detect_runtime() -> str:
    """Return ``'colab'``, ``'kaggle'``, or ``'local'``."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    if (
        "google.colab" in sys.modules
        or os.environ.get("COLAB_RELEASE_TAG")
        or os.environ.get("COLAB_GPU") is not None
    ):
        return "colab"
    return "local"


def _read_mem_gib() -> tuple[float | None, float | None]:
    try:
        mem_kb: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("MemTotal:", "MemAvailable:")):
                    k, v = line.split(":", 1)
                    mem_kb[k] = int(v.strip().split()[0])
        if "MemTotal" in mem_kb and "MemAvailable" in mem_kb:
            return mem_kb["MemAvailable"] / 1048576.0, mem_kb["MemTotal"] / 1048576.0
    except OSError:
        pass
    return None, None


def setup_paths_and_report(
    repo_dir: str | Path,
    *,
    use_google_drive: bool = False,
    drive_state_dir: str = "/content/drive/MyDrive/DataClean_state",
    min_free_gb: float = 25.0,
) -> dict[str, Path | str]:
    """Configure persistent state & cache dirs for Colab/Kaggle/local and print diagnostics."""
    runtime = detect_runtime()
    repo_path = Path(repo_dir).expanduser().resolve()

    if runtime == "colab" and use_google_drive:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive")
        state_base = Path(drive_state_dir).expanduser().resolve()
    elif runtime == "kaggle":
        state_base = Path("/kaggle/working/DataClean_state").resolve()
    else:
        state_base = repo_path

    # Route heavy HF scratch/cache away from Kaggle's limited /kaggle/working quota.
    if runtime == "kaggle":
        candidates = [Path("/kaggle/temp"), Path("/tmp"), state_base]
        existing = [p for p in candidates if p.exists()]
        cache_root = max(existing, key=lambda p: shutil.disk_usage(p).free) / "hf_cache"
    else:
        cache_root = Path("/tmp/dataclean_hf_cache") if Path("/tmp").exists() else (state_base / "hf_cache")

    artifacts_dir = state_base / "artifacts"
    state_dir = state_base / "_state"
    logs_dir = state_base / "logs"
    for d in (artifacts_dir, state_dir, logs_dir, cache_root):
        d.mkdir(parents=True, exist_ok=True)

    # Link repo-local artifacts/_state/logs to persistent storage when external.
    if state_base != repo_path:
        for name, target in (("artifacts", artifacts_dir), ("_state", state_dir), ("logs", logs_dir)):
            link = repo_path / name
            if link.is_symlink():
                if link.resolve() != target.resolve():
                    link.unlink()
                    link.symlink_to(target)
            elif not link.exists():
                link.symlink_to(target)

    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root / "hub"))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    avail_gb, total_gb = _read_mem_gib()
    print(f"Runtime:   {runtime} | Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"CPU cores: {os.cpu_count()}")
    if avail_gb is not None and total_gb is not None:
        print(f"RAM:       {avail_gb:.1f} GiB available / {total_gb:.1f} GiB total")
    print(f"State dir: {state_base}")
    print(f"HF cache:  {cache_root}")

    seen_mounts: set[str] = set()
    for label, p in (("state", state_base), ("cache", cache_root), ("/tmp", Path("/tmp"))):
        if not p.exists():
            continue
        key = str(p.resolve())
        if key in seen_mounts:
            continue
        seen_mounts.add(key)
        usage = shutil.disk_usage(p)
        free_gb = usage.free / (1024**3)
        tot_gb = usage.total / (1024**3)
        print(f"Disk [{label:<5s}] {str(p):<38s} {free_gb:6.1f} GiB free / {tot_gb:6.1f} GiB total")
        if free_gb < min_free_gb:
            print(f"WARNING: Low disk on {p}: {free_gb:.1f} GiB free (< {min_free_gb:.0f} GiB).")
    if runtime == "kaggle":
        print(
            "Kaggle note: /kaggle/working has a tight quota and resets between sessions "
            "unless committed; HF backup/restore keeps progress safe across resets."
        )

    return {
        "runtime": runtime,
        "repo_dir": repo_path,
        "state_base": state_base,
        "artifacts_dir": artifacts_dir,
        "state_dir": state_dir,
        "logs_dir": logs_dir,
        "cache_root": cache_root,
    }


def _is_interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def load_hf_token(*, env_var: str = "HF_TOKEN", interactive: bool | None = None) -> str:
    """Resolve HF token securely without printing or logging its value."""
    val = os.environ.get(env_var)
    if val and val.strip():
        tok = val.strip()
        os.environ[env_var] = tok
        print(f"{env_var} source: os.environ['{env_var}']")
        return tok

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        sec = userdata.get(env_var)
        if sec and str(sec).strip():
            tok = str(sec).strip()
            os.environ[env_var] = tok
            print(f"{env_var} source: google.colab.userdata")
            return tok
    except Exception:
        pass

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        sec = UserSecretsClient().get_secret(env_var)
        if sec and str(sec).strip():
            tok = str(sec).strip()
            os.environ[env_var] = tok
            print(f"{env_var} source: kaggle_secrets")
            return tok
    except Exception:
        pass

    allow_prompt = _is_interactive() if interactive is None else interactive
    if allow_prompt:
        sec = getpass.getpass(f"{env_var}: ").strip()
        if sec:
            os.environ[env_var] = sec
            print(f"{env_var} source: interactive getpass")
            return sec

    runtime = detect_runtime()
    raise RuntimeError(
        f"Missing {env_var} in {runtime} environment. "
        "Set it via environment variable, Colab Secrets (key icon), or Kaggle Secrets "
        "(Add-ons -> Secrets -> HF_TOKEN) with notebook access enabled."
    )


def load_gh_token() -> str | None:
    """Optionally resolve GH_TOKEN / GITHUB_TOKEN for private GitHub clones."""
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            sec = userdata.get(name)
            if sec and str(sec).strip():
                return str(sec).strip()
        except Exception:
            pass
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            sec = UserSecretsClient().get_secret(name)
            if sec and str(sec).strip():
                return str(sec).strip()
        except Exception:
            pass
    return None


def _match_dataset_by_suffix(datasets: Sequence[dict[str, Any]], suffix: str) -> str | None:
    low = suffix.lower()
    for ds in datasets:
        rid = str(ds["id"])
        name = rid.split("/", 1)[-1].lower()
        if name == low:
            return rid
    return None


def discover_hf_context(
    token: str,
    *,
    namespace: str | None = None,
    include_markers: bool = True,
) -> dict[str, Any]:
    """Derive HF user/namespace, live dataset/model inventory, and canonical stage repos.

    Extracts ONLY safe fields from ``whoami()`` — never prints or returns raw
    auth/email dicts.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.whoami()
    hf_user = str(info.get("name") or "").strip()
    if not hf_user:
        raise RuntimeError("HF whoami() did not return a username.")
    orgs = [str(o.get("name")).strip() for o in (info.get("orgs") or []) if isinstance(o, dict) and o.get("name")]
    auth_info = info.get("auth") if isinstance(info.get("auth"), dict) else {}
    access_token_info = auth_info.get("accessToken") if isinstance(auth_info.get("accessToken"), dict) else {}
    token_role = access_token_info.get("role") or auth_info.get("type") or "unknown"

    ns = (namespace or hf_user).strip()

    datasets: list[dict[str, Any]] = []
    for ds in api.list_datasets(author=ns):
        rid = str(ds.id)
        entry: dict[str, Any] = {
            "id": rid,
            "private": bool(getattr(ds, "private", False)),
            "last_modified": str(getattr(ds, "last_modified", "") or "")[:19],
            "markers": {},
            "shard_count": 0,
        }
        if include_markers:
            try:
                files = list(api.list_repo_files(repo_id=rid, repo_type="dataset"))
            except Exception:
                files = []
            fset = set(files)
            entry["shard_count"] = sum(
                1 for f in files if f.endswith(".bin.zst") or f.endswith(".bin")
            )
            entry["markers"] = {
                "tok_v2": any(f.endswith("tokenizer_v2/tokenizer.json") for f in files),
                "tok_v1": "tok_superbpe_1b/final_model/tokenizer.json" in fset,
                "val_holdout": any(f.endswith("val_holdout.jsonl") for f in files),
                "manifest": any(f.endswith("manifest.json") for f in files),
                "domain_stats": any(f.endswith("domain_stats.json") for f in files),
                "filter_stats": any(f.endswith("filter_stats.json") for f in files),
                "cursors": sorted(f for f in files if f.startswith("_state/") and f.endswith("_cursor.json")),
            }
        datasets.append(entry)

    models: list[dict[str, Any]] = []
    for mdl in api.list_models(author=ns):
        models.append(
            {
                "id": str(mdl.id),
                "private": bool(getattr(mdl, "private", False)),
                "last_modified": str(getattr(mdl, "last_modified", "") or "")[:19],
            }
        )

    ablation_1b = _match_dataset_by_suffix(datasets, "nano-ablation-1b")
    ablation_1b_runs = _match_dataset_by_suffix(datasets, "nano-ablation-1b-runs")
    if ablation_1b_runs is None:
        for ds in datasets:
            if ds["markers"].get("tok_v1"):
                ablation_1b_runs = ds["id"]
                break

    repos = {
        "ablation_1b": ablation_1b or f"{ns}/nano-ablation-1b",
        "ablation_1b_runs": ablation_1b_runs or f"{ns}/nano-ablation-1b-runs",
        "stage1_repo": f"{ns}/nano-pretrain-20b-stage1",
        "stage2_repo": f"{ns}/nano-anneal-3b",
        "sft_repo": f"{ns}/nano-posttrain-general-search",
    }

    print(f"HF user: {hf_user} | orgs: {orgs} | namespace: {ns} | token_role: {token_role}")
    print(f"Discovered {len(datasets)} dataset(s), {len(models)} model(s) under '{ns}':")
    for ds in datasets:
        if include_markers:
            mk = ds["markers"]
            flags = [k for k in ("tok_v2", "tok_v1", "val_holdout", "manifest", "domain_stats", "filter_stats") if mk.get(k)]
            if mk.get("cursors"):
                flags.append(f"cursors={len(mk['cursors'])}")
            print(
                f"  [ds] {ds['id']:<42s} private={str(ds['private']):<5s} "
                f"shards={ds['shard_count']:<4d} markers={flags}"
            )
        else:
            print(f"  [ds] {ds['id']:<42s} private={str(ds['private']):<5s} modified={ds['last_modified']}")
    print("Derived stage repos:")
    for k, v in repos.items():
        print(f"  {k:<18s} = {v}")

    return {
        "hf_user": hf_user,
        "orgs": orgs,
        "namespace": ns,
        "token_role": token_role,
        "datasets": datasets,
        "models": models,
        "repos": repos,
    }


def ensure_repo_private(
    repo_id: str,
    token: str,
    *,
    repo_type: str = "dataset",
    allow_create: bool = False,
) -> bool:
    """Return True if repo exists (or was created when ``allow_create=True``)."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type, token=token)
        print(f"Repo OK: {repo_id} (type={repo_type}, private={info.private})")
        return True
    except (RepositoryNotFoundError, HfHubHTTPError):
        if not allow_create:
            print(f"Repo NOT FOUND (allow_create=False): {repo_id}")
            return False
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True, token=token)
        print(f"Repo CREATED (private=True): {repo_id}")
        return True


def count_remote_shards(
    repo_id: str,
    path_prefix: str,
    token: str,
    *,
    arm: str = "superbpe",
    split: str = "train",
) -> int:
    """Count packed ``.bin`` / ``.bin.zst`` shards under ``<prefix>/shards_<arm>/<split>/``."""
    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (RepositoryNotFoundError, HfHubHTTPError):
        return 0
    pref = f"{path_prefix.strip('/')}/shards_{arm}/{split}/"
    return sum(1 for f in files if f.startswith(pref) and (f.endswith(".bin.zst") or f.endswith(".bin")))


def _cursor_progress_key(payload: Mapping[str, Any]) -> tuple[int, int]:
    next_shard = int(payload.get("next_shard_index", payload.get("next_shard", 0)) or 0)
    total_toks = int(payload.get("total_tokens", 0) or 0)
    return (next_shard, total_toks)


def restore_cursor_if_newer(
    repo_id: str,
    remote_cursor_path: str,
    local_cursor_path: str | Path,
    token: str,
) -> dict[str, Any] | None:
    """Download remote cursor JSON if local is missing or strictly behind remote."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    local_path = Path(local_cursor_path).expanduser()
    local_payload: dict[str, Any] | None = None
    if local_path.is_file():
        try:
            local_payload = json.loads(local_path.read_text(encoding="utf-8"))
        except Exception:
            local_payload = None

    api = HfApi(token=token)
    try:
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (RepositoryNotFoundError, HfHubHTTPError):
        return local_payload
    if remote_cursor_path not in files:
        return local_payload

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=remote_cursor_path,
        repo_type="dataset",
        token=token,
    )
    remote_payload = json.loads(Path(cached).read_text(encoding="utf-8"))
    if local_payload is None or _cursor_progress_key(remote_payload) > _cursor_progress_key(local_payload):
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(json.dumps(remote_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            f"Restored NEWER cursor from HF {repo_id}:{remote_cursor_path} -> {local_path} "
            f"(progress={_cursor_progress_key(remote_payload)})"
        )
        return remote_payload
    print(
        f"Kept local cursor {local_path} "
        f"(local={_cursor_progress_key(local_payload)} >= remote={_cursor_progress_key(remote_payload)})"
    )
    return local_payload


def restore_dir_from_hf(
    repo_id: str,
    remote_prefix: str,
    local_dir: str | Path,
    filenames: Sequence[str],
    token: str,
) -> bool:
    """Restore expected files from ``repo_id:<remote_prefix>/<fn>`` if missing locally."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    dst_dir = Path(local_dir).expanduser().resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)
    if all((dst_dir / fn).is_file() and (dst_dir / fn).stat().st_size > 0 for fn in filenames):
        return True

    api = HfApi(token=token)
    try:
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (RepositoryNotFoundError, HfHubHTTPError):
        return False

    pref = remote_prefix.strip("/")
    for fn in filenames:
        rpath = f"{pref}/{fn}" if pref else fn
        if rpath not in files:
            return False

    for fn in filenames:
        dst = dst_dir / fn
        if dst.is_file() and dst.stat().st_size > 0:
            continue
        rpath = f"{pref}/{fn}" if pref else fn
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=rpath,
            repo_type="dataset",
            token=token,
        )
        dst.write_bytes(Path(cached).read_bytes())
        print(f"Restored {rpath} -> {dst} ({dst.stat().st_size:,} bytes)")
    return True


def upload_files_to_hf(
    repo_id: str,
    token: str,
    entries: Sequence[tuple[str | Path, str]],
    *,
    private: bool = True,
    commit_message: str = "backup artifacts",
) -> None:
    """Commit one or more local files to a HF dataset repo in a single commit."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=token)
    ops = [
        CommitOperationAdd(path_in_repo=rpath.lstrip("/"), path_or_fileobj=str(Path(lpath).resolve()))
        for lpath, rpath in entries
    ]
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message=commit_message,
        token=token,
    )
    print(f"Uploaded {len(ops)} file(s) to {repo_id}: {[r for _, r in entries]}")


def stream_cmd_with_log(
    cmd: Sequence[str],
    *,
    cwd: str | Path,
    log_path: str | Path,
    extra_env: Mapping[str, str] | None = None,
) -> int:
    """Run subprocess with unbuffered live stdout tee'd to ``log_path``."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)

    log_file = Path(log_path).expanduser().resolve()
    log_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running command (log -> {log_file}):", " ".join(str(c) for c in cmd), flush=True)

    with log_file.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                lf.write(line)
                lf.flush()
        except KeyboardInterrupt:
            proc.terminate()
            proc.wait(timeout=15)
            print("\nInterrupted cleanly (KeyboardInterrupt). Re-run this cell to resume from the last committed HF shard.")
            return 130
        return int(proc.wait())


__all__ = [
    "count_remote_shards",
    "detect_runtime",
    "discover_hf_context",
    "ensure_repo_private",
    "load_gh_token",
    "load_hf_token",
    "restore_cursor_if_newer",
    "restore_dir_from_hf",
    "setup_paths_and_report",
    "stream_cmd_with_log",
    "upload_files_to_hf",
]
