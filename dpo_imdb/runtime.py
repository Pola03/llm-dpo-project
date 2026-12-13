"""Experiment state, reproducibility, caching and GPU memory recovery."""

import gc
import hashlib
import json
import platform
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from uuid import uuid4

import numpy as np
import torch


@dataclass(frozen=True)
class RunContext:
    """The active seed, device, and cache policy for one experiment run."""

    config: dict
    device: torch.device
    environment: dict
    config_id: str
    betas: tuple[float, ...]
    exploratory: bool = False
    rerun_phases: frozenset[str] = frozenset()
    force_overwrite: bool = False
    skip_completed: bool = True

    @property
    def mode(self) -> str:
        return self.config["mode"]

    @property
    def split_seed(self) -> int:
        return self.config.get("split_seed", self.config["seed"])


def capture_environment(device: torch.device) -> dict:
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "datasets",
                "numpy",
                "pandas",
                "matplotlib",
                "tqdm",
                "huggingface_hub",
                "safetensors",
            )
        },
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "vram_gib": (
            round(torch.cuda.get_device_properties(device).total_memory / 2**30, 2)
            if cuda
            else None
        ),
        "bitwise_gpu_determinism": False,
    }


def configuration_id(config: dict, environment: dict) -> str:
    """Use the same cache namespace as the Colab notebook."""
    return digest(
        {
            "config": config,
            "python": environment["python"],
            "software": {
                k: environment["packages"][k]
                for k in ("torch", "transformers", "datasets", "numpy")
            },
        }
    )


def seed_everything(ctx, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def seed_for(ctx, *parts):
    payload = json.dumps([ctx.config["seed"], *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def chunks(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def autocast(ctx, enabled):
    return (
        torch.autocast("cuda", dtype=torch.float16)
        if enabled and ctx.device.type == "cuda"
        else nullcontext()
    )


# Stage persistence and recovery


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def file_manifest(path):
    return {
        p.relative_to(path).as_posix(): file_hash(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and p != path / "_complete.json"
    }


def clear_memory(ctx):
    gc.collect()
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()


def profile_start(ctx):
    if ctx.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def profile_end(ctx, start):
    cuda = ctx.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
    return dict(
        seconds=round(time.perf_counter() - start, 3),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2) if cuda else None,
        peak_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 2) if cuda else None,
    )


def run_stage(ctx, path, phase, inputs, build):
    key = digest(dict(configuration=ctx.config_id, phase=phase, inputs=inputs))
    marker = path / "_complete.json"
    if marker.is_file():
        try:
            previous = read_json(marker)
            intact = (
                previous["key"] == key
                and previous["files"] == file_manifest(path)
                and previous["artifact_id"] == digest(previous["files"])
            )
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
            intact = False
        if intact and ctx.skip_completed and phase not in ctx.rerun_phases:
            print(f"Reused {phase}: {path.name}")
            return previous
        if intact and not ctx.force_overwrite:
            raise RuntimeError(f"Set FORCE_OVERWRITE=True to rerun completed stage {phase}: {path}")
        if not intact:
            print(f"Rebuilding stale or inconsistent stage {phase}: {path.name}")

    path.parent.mkdir(parents=True, exist_ok=True)
    work = path.with_name(f".{path.name}.{uuid4().hex}.partial")
    backup = work.with_suffix(".previous")
    work.mkdir()
    clear_memory(ctx)
    start = profile_start(ctx)
    try:
        details = build(work) or {}
        files = file_manifest(work)
        assert files, f"Stage {phase} has no outputs"
        profile = with_attempt_peaks(profile_end(ctx, start), details.get("attempts", []))
        metadata = dict(
            key=key,
            inputs=inputs,
            phase=phase,
            files=files,
            artifact_id=digest(files),
            details=details,
            profile=profile,
            environment=ctx.environment,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        write_json(work / "_complete.json", metadata)
        if path.exists():
            path.rename(backup)
        try:
            work.rename(path)
        except BaseException:
            if backup.exists():
                backup.rename(path)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if work.exists():
            shutil.rmtree(work)
        clear_memory(ctx)
    print(f"Completed {phase}: {path.name} | {metadata['profile']}")
    return metadata


def retry_oom(ctx, action, batch_size, attempts=None):
    """Retry from the start of this operation, releasing the failed stack before retrying."""
    if attempts is None:
        attempts = []
    while True:
        start = profile_start(ctx)
        try:
            result = action(batch_size)
        except torch.cuda.OutOfMemoryError:
            attempts.append(dict(batch_size=batch_size, status="oom", **profile_end(ctx, start)))
            if batch_size == 1:
                raise
        except FloatingPointError as error:
            attempts.append(
                dict(
                    batch_size=batch_size,
                    status="numerical_error",
                    error=str(error),
                    **profile_end(ctx, start),
                )
            )
            raise
        else:
            attempts.append(
                dict(batch_size=batch_size, status="complete", **profile_end(ctx, start))
            )
            return result, attempts
        batch_size = max(1, batch_size // 2)
        print(
            f"CUDA OOM. Restarting this operation from its original inputs with batch size {batch_size}."
        )
        clear_memory(ctx)


def with_attempt_peaks(profile, attempts):
    # Each retry has its own counters, so retain the peak across all attempts.
    result = profile.copy()
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        if profile[key] is not None:
            result[key] = max([profile[key], *[attempt[key] for attempt in attempts]])
    return result


def artifact(meta):
    return meta["artifact_id"]


def atomic_json(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    write_json(temporary, data)
    temporary.replace(path)
