"""Shared GPU locks and a per-user three-device cap by physical UUID."""

from __future__ import annotations

import contextlib
import fcntl
import os
import subprocess
import pwd
from pathlib import Path
from typing import Iterator, Tuple


def query_gpu_inventory() -> list[dict]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        gpus.append({
            "index": int(parts[0]),
            "name": parts[1],
            "uuid": parts[2],
            "mem_used_mib": int(parts[3]),
            "mem_free_mib": int(parts[4]),
            "mem_total_mib": int(parts[5]),
            "util_pct": int(parts[6]),
        })
    return gpus


def query_user_active_gpu_uuids(username: str | None = None) -> set[str]:
    uid = os.getuid() if username is None else pwd.getpwnam(username).pw_uid
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    uuids = set()
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        uuid, pid_s = [p.strip() for p in line.split(",")[:2]]
        try:
            owner = subprocess.check_output(["ps", "-o", "uid=", "-p", pid_s], text=True).strip()
            if owner == str(uid):
                uuids.add(uuid)
        except subprocess.CalledProcessError:
            continue
    return uuids


def select_gpu(preferred_index: int | None = None, min_free_mib: int = 8000, max_user_gpus: int = 3) -> Tuple[int, str]:
    gpus = query_gpu_inventory()
    active_uuids = query_user_active_gpu_uuids()

    # If preferred index is specified, validate cap and free memory
    if preferred_index is not None:
        g = next((x for x in gpus if x["index"] == preferred_index), None)
        if g is None:
            raise RuntimeError(f"GPU index {preferred_index} not found")
        if g["uuid"] not in active_uuids and len(active_uuids) >= max_user_gpus:
            raise RuntimeError(
                f"Cannot take new GPU {preferred_index} ({g['uuid']}): the current user already uses "
                f"{len(active_uuids)}/{max_user_gpus} GPUs ({sorted(active_uuids)})."
            )
        if g["mem_free_mib"] < min_free_mib:
            raise RuntimeError(
                f"GPU {preferred_index} only has {g['mem_free_mib']} MiB free (< {min_free_mib} MiB)."
            )
        return g["index"], g["uuid"]

    # Otherwise: if already at cap, pick among active_uuids with enough free memory; else pick idlest GPU
    candidates = [g for g in gpus if g["mem_free_mib"] >= min_free_mib]
    if len(active_uuids) >= max_user_gpus:
        candidates = [g for g in candidates if g["uuid"] in active_uuids]
    if not candidates:
        raise RuntimeError(
            f"No eligible GPU available within {max_user_gpus}-GPU cap (active={sorted(active_uuids)})."
        )
    candidates.sort(key=lambda g: (g["util_pct"], -g["mem_free_mib"]))
    best = candidates[0]
    return best["index"], best["uuid"]


@contextlib.contextmanager
def shared_gpu_lock(gpu_uuid: str, lock_dir: str | Path = Path(__file__).resolve().parents[1] / ".locks") -> Iterator[str]:
    """Acquire a strictly SHARED (LOCK_SH) flock for the GPU UUID."""
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = os.path.join(lock_dir, f".{gpu_uuid}.shared.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDONLY, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        yield lock_path
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
