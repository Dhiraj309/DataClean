"""Shared Colab/Kaggle/local helpers for DataClean's HF-only pipeline notebooks.

Storage & Resume Policy:
  - HF-only persistence (zero Google Drive, no reliance on local VM disks).
  - Ephemeral scratch dirs hold only in-flight shards/files; local copies are
    deleted only after remote existence + byte-size verification on HF.
  - All Hugging Face repo IDs are derived dynamically from ``HF_TOKEN``
    (``whoami()["name"]`` or an explicit ``namespace`` override).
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
    min_free_gb: float = 25.0,
) -> dict[str, Path | str]:
    """Configure ephemeral HF-only scratch/cache dirs and print disk diagnostics."""
    runtime = detect_runtime()
    repo_path = Path(repo_dir).expanduser().resolve()

    if runtime == "kaggle":
        candidates = [Path("/kaggle/temp"), Path("/tmp"), Path("/kaggle/working")]
        existing = [p for p in candidates if p.exists()]
        scratch_root = max(existing, key=lambda p: shutil.disk_usage(p).free) / "dataclean_scratch"
    else:
        scratch_root = Path("/tmp/dataclean_scratch") if Path("/tmp").exists() else (repo_path / ".scratch")

    artifacts_dir = scratch_root / "artifacts"
    state_dir = scratch_root / "_state"
    logs_dir = scratch_root / "logs"
    cache_root = scratch_root / "hf_cache"
    for d in (artifacts_dir, state_dir, logs_dir, cache_root):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root / "hub"))
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    avail_gb, total_gb = _read_mem_gib()
    print(f"Runtime:     {runtime} | Python {sys.version.split()[0]} ({platform.platform()})")
    print(f"Persistence: HF-ONLY (ephemeral local scratch — safe to lose VM at any time)")
    print(f"CPU cores:   {os.cpu_count()}")
    if avail_gb is not None and total_gb is not None:
        print(f"RAM:         {avail_gb:.1f} GiB available / {total_gb:.1f} GiB total")
    print(f"Scratch dir: {scratch_root}")
    print(f"HF cache:    {cache_root}")

    seen_mounts: set[str] = set()
    for label, p in (("scratch", scratch_root), ("/tmp", Path("/tmp")), ("repo", repo_path)):
        if not p.exists():
            continue
        key = str(p.resolve())
        if key in seen_mounts:
            continue
        seen_mounts.add(key)
        usage = shutil.disk_usage(p)
        free_gb = usage.free / (1024**3)
        tot_gb = usage.total / (1024**3)
        print(f"Disk [{label:<7s}] {str(p):<38s} {free_gb:6.1f} GiB free / {tot_gb:6.1f} GiB total")
        if free_gb < min_free_gb:
            print(
                f"WARNING: LOW EPHEMERAL SCRATCH DISK on {p}: "
                f"{free_gb:.1f} GiB free (< {min_free_gb:.0f} GiB)."
            )

    return {
        "runtime": runtime,
        "repo_dir": repo_path,
        "scratch_root": scratch_root,
        "artifacts_dir": artifacts_dir,
        "state_dir": state_dir,
        "logs_dir": logs_dir,
        "cache_root": cache_root,
    }


def cleanup_stale_scratch_shards(scratch_dir: str | Path) -> int:
    """Remove leftover ``.bin``, ``.bin.zst``, ``.u64.zst``, and ``.tmp`` files in scratch."""
    root = Path(scratch_dir).expanduser()
    if not root.exists():
        return 0
    removed = 0
    for pattern in ("*.bin", "*.bin.zst", "*.u64", "*.u64.zst", "*.tmp"):
        for fpath in root.rglob(pattern):
            if fpath.is_file():
                try:
                    fpath.unlink()
                    removed += 1
                except OSError:
                    pass
    if removed:
        print(f"Cleaned {removed} leftover scratch shard/temp file(s) under {root}")
    return removed


def wipe_local_cursor(local_cursor_path: str | Path) -> None:
    """Delete any stale local cursor so HF's remote cursor is always single source of truth."""
    p = Path(local_cursor_path).expanduser()
    if p.exists():
        p.unlink()
        print(f"Cleared stale local cursor (HF is single source of truth): {p}")


def _has_ipython_kernel() -> bool:
    try:
        ip = get_ipython()  # type: ignore[name-defined]
        return ip is not None
    except NameError:
        return False
    except Exception:
        return False


def _is_interactive() -> bool:
    """Return True for interactive terminals, Colab, and non-batch Jupyter/Kaggle sessions."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "batch":
        return False
    if os.environ.get("CI", "").strip().lower() in {"1", "true"}:
        return False
    if detect_runtime() == "colab":
        return True
    if _has_ipython_kernel():
        return True
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except Exception:
        return False


def load_hf_token(*, env_var: str = "HF_TOKEN", interactive: bool = True) -> str:
    """Resolve HF token from env -> Colab/Kaggle Secrets -> hidden getpass prompt.

    Never prints, logs, or echoes the token value. Caches the resolved token in
    ``os.environ[env_var]`` for subsequent cells and subprocesses.
    """
    val = os.environ.get(env_var)
    if val and val.strip():
        tok = val.strip()
        os.environ[env_var] = tok
        print(f"{env_var} source: os.environ['{env_var}']")
        return tok

    runtime = detect_runtime()

    if runtime == "colab":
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

    if runtime == "kaggle":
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

    if interactive and _is_interactive():
        try:
            raw = getpass.getpass(f"Enter {env_var} (hidden input): ")
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError(
                f"Cancelled reading {env_var} interactively ({type(exc).__name__}). "
                f"Set {env_var} via environment variable, Colab Secrets (key icon), "
                "or Kaggle Secrets (Add-ons -> Secrets)."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Interactive prompt for {env_var} unavailable ({type(exc).__name__}). "
                f"Set {env_var} via environment variable, Colab Secrets (key icon), "
                "or Kaggle Secrets (Add-ons -> Secrets)."
            ) from exc
        tok = raw.strip()
        if not tok:
            raise RuntimeError(
                f"Empty {env_var} entered. "
                f"Provide a valid token or set {env_var} via env var, Colab Secrets, or Kaggle Secrets."
            )
        os.environ[env_var] = tok
        print(f"{env_var} source: interactive getpass (cached in os.environ['{env_var}'])")
        return tok

    raise RuntimeError(
        f"Missing {env_var} in {runtime} environment. "
        "Set it via environment variable, Colab Secrets (key icon), or Kaggle Secrets "
        f"(Add-ons -> Secrets -> {env_var}) with notebook access enabled."
    )


def load_gh_token(*, interactive: bool = False) -> str | None:
    """Optionally resolve GH_TOKEN / GITHUB_TOKEN for private GitHub clones."""
    runtime = detect_runtime()
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(name)
        if val and val.strip():
            return val.strip()
        if runtime == "colab":
            try:
                from google.colab import userdata  # type: ignore[import-not-found]

                sec = userdata.get(name)
                if sec and str(sec).strip():
                    return str(sec).strip()
            except Exception:
                pass
        if runtime == "kaggle":
            try:
                from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

                sec = UserSecretsClient().get_secret(name)
                if sec and str(sec).strip():
                    return str(sec).strip()
            except Exception:
                pass
    if interactive and _is_interactive():
        try:
            raw = getpass.getpass("Enter GH_TOKEN (hidden input): ")
        except Exception:
            return None
        tok = raw.strip()
        if tok:
            os.environ["GH_TOKEN"] = tok
            return tok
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
                "logs": sorted(f for f in files if f.startswith("logs/") or f.endswith(".log")),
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
            if mk.get("logs"):
                flags.append(f"logs={len(mk['logs'])}")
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


def inspect_remote_cursor(
    repo_id: str,
    remote_cursor_path: str,
    token: str,
) -> dict[str, Any] | None:
    """Read remote cursor metadata directly from HF (single source of truth)."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="dataset", token=token)
        last_mod = str(getattr(info, "last_modified", "") or "")[:19]
        files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    except (RepositoryNotFoundError, HfHubHTTPError):
        print(f"No remote cursor (repo missing/inaccessible): {repo_id}")
        return None
    if remote_cursor_path not in files:
        print(f"No remote cursor yet at {repo_id}:{remote_cursor_path}")
        return None

    cached = hf_hub_download(repo_id=repo_id, filename=remote_cursor_path, repo_type="dataset", token=token)
    payload = json.loads(Path(cached).read_text(encoding="utf-8"))
    next_shard = int(payload.get("next_shard_index", payload.get("next_shard", 0)) or 0)
    total_toks = int(payload.get("total_tokens", 0) or 0)
    print(
        f"HF cursor {repo_id}:{remote_cursor_path} | "
        f"next_shard_index={next_shard} total_tokens={total_toks:,} last_modified={last_mod}"
    )
    return payload


def restore_dir_from_hf(
    repo_id: str,
    remote_prefix: str,
    local_dir: str | Path,
    filenames: Sequence[str],
    token: str,
) -> bool:
    """Pull expected files from ``repo_id:<remote_prefix>/<fn>`` into ephemeral scratch."""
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
        print(f"Pulled from HF: {repo_id}:{rpath} ({dst.stat().st_size:,} bytes)")
    return True


def push_and_verify_hf(
    repo_id: str,
    token: str,
    entries: Sequence[tuple[str | Path, str]],
    *,
    private: bool = True,
    commit_message: str = "upload artifacts",
    delete_local_after_verify: bool = False,
) -> dict[str, int]:
    """Commit files to HF Hub, verify remote existence + byte sizes, then optionally delete local."""
    from huggingface_hub import CommitOperationAdd, HfApi

    resolved: list[tuple[Path, str, int]] = []
    for lpath, rpath in entries:
        lp = Path(lpath).expanduser().resolve()
        if not lp.is_file():
            raise FileNotFoundError(f"Cannot upload missing file: {lp}")
        resolved.append((lp, rpath.lstrip("/"), int(lp.stat().st_size)))

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True, token=token)
    ops = [
        CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(lp))
        for lp, rpath, _ in resolved
    ]
    api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=ops,
        commit_message=commit_message,
        token=token,
    )

    remote_paths = [rpath for _, rpath, _ in resolved]
    infos = api.get_paths_info(repo_id=repo_id, paths=remote_paths, repo_type="dataset", token=token)
    remote_sizes: dict[str, int] = {
        str(getattr(item, "path", "")): int(getattr(item, "size", -1))
        for item in infos
    }
    for lp, rpath, expected_size in resolved:
        got_size = remote_sizes.get(rpath)
        if got_size is None:
            raise RuntimeError(f"HF verification FAILED: missing remote file {repo_id}:{rpath}")
        if got_size != expected_size:
            raise RuntimeError(
                f"HF verification FAILED for {repo_id}:{rpath}: "
                f"remote={got_size} bytes != local={expected_size} bytes"
            )

    print(f"Verified on HF ({repo_id}): {len(resolved)} file(s) matched exact byte sizes.")
    if delete_local_after_verify:
        for lp, _, _ in resolved:
            if lp.exists():
                lp.unlink()
        print(f"Deleted {len(resolved)} verified local scratch file(s).")
    return {rpath: sz for _, rpath, sz in resolved}


def upload_log_and_stats_safe(
    repo_id: str,
    token: str,
    *,
    log_path: str | Path,
    extra_files: Sequence[tuple[str | Path, str]] = (),
    remote_log_path: str | None = None,
    private: bool = True,
) -> None:
    """Best-effort diagnostics upload for ``try ... finally`` blocks."""
    entries: list[tuple[Path, str]] = []
    lp = Path(log_path).expanduser()
    if lp.is_file() and lp.stat().st_size > 0:
        rlog = remote_log_path or f"logs/{lp.name}"
        entries.append((lp, rlog))
    for fp, rpath in extra_files:
        p = Path(fp).expanduser()
        if p.is_file() and p.stat().st_size > 0:
            entries.append((p, rpath))
    if not entries:
        return
    try:
        push_and_verify_hf(
            repo_id,
            token,
            entries,
            private=private,
            commit_message=f"upload diagnostics ({lp.name})",
            delete_local_after_verify=False,
        )
    except Exception as exc:
        print(f"WARNING: diagnostics upload to {repo_id} failed ({type(exc).__name__}: {exc})")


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
            print("\nInterrupted cleanly (KeyboardInterrupt). Re-run this cell to resume from HF.")
            return 130
        return int(proc.wait())


__all__ = [
    "cleanup_stale_scratch_shards",
    "count_remote_shards",
    "detect_runtime",
    "discover_hf_context",
    "ensure_repo_private",
    "inspect_remote_cursor",
    "load_gh_token",
    "load_hf_token",
    "push_and_verify_hf",
    "restore_dir_from_hf",
    "setup_paths_and_report",
    "stream_cmd_with_log",
    "upload_log_and_stats_safe",
    "wipe_local_cursor",
]
