"""Cloud RTX 4090 preflight check (GPU VRAM, compute capability >= 7.5, Docker, disk, vLLM cmd)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from copatch_rl.manifest import FrozenManifest, verify_frozen_manifest


@dataclass(frozen=True)
class GPUInfo:
    name: str
    memory_total_mib: int
    compute_cap: str
    compute_major: int
    compute_minor: int
    vllm_compatible: bool


def parse_nvidia_smi_csv(stdout: str) -> list[GPUInfo]:
    """Parse nvidia-smi CSV rows (`name, memory.total, compute_cap`)."""
    gpus: list[GPUInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"Unexpected nvidia-smi CSV row: {raw_line!r}")
        name = parts[0]
        mem_mib = int(float(parts[1]))
        cap = parts[2]
        major_str, _, minor_str = cap.partition(".")
        major = int(major_str)
        minor = int(minor_str or "0")
        compatible = (major, minor) >= (7, 5)
        gpus.append(
            GPUInfo(
                name=name,
                memory_total_mib=mem_mib,
                compute_cap=cap,
                compute_major=major,
                compute_minor=minor,
                vllm_compatible=compatible,
            )
        )
    return gpus


def build_vllm_command(
    *,
    model_path_or_id: str,
    served_model_name: str,
    wave: str,
    port: int = 8000,
    max_model_len: int = 16384,
    quantization: str = "awq_marlin",
    gpu_memory_utilization: float | None = None,
) -> list[str]:
    """Generate the frozen Qwen3-8B-AWQ vLLM serve command for the requested wave."""
    if gpu_memory_utilization is None:
        if wave == "wave1":
            util = 0.85
        elif wave == "wave4":
            util = 0.45
        else:
            util = 0.55
    else:
        util = gpu_memory_utilization
    if not 0.1 <= util <= 0.95:
        raise ValueError(f"gpu_memory_utilization out of range: {util}")

    cmd = [
        "vllm",
        "serve",
        model_path_or_id,
        "--served-model-name",
        served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        f"{util:.2f}",
        "--max-model-len",
        str(max_model_len),
        "--dtype",
        "auto",
    ]
    if quantization and quantization != "none":
        cmd.extend(["--quantization", quantization])
    return cmd


def _probe_gpu() -> tuple[list[GPUInfo], str | None]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError as exc:
        return [], f"nvidia-smi unavailable: {exc}"
    if proc.returncode != 0:
        return [], proc.stderr.strip() or f"nvidia-smi exited {proc.returncode}"
    return parse_nvidia_smi_csv(proc.stdout), None


def _probe_docker() -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError as exc:
        return False, f"docker CLI unavailable: {exc}"
    if proc.returncode != 0:
        return False, proc.stderr.strip() or f"docker info exited {proc.returncode}"
    return True, proc.stdout.strip()


def measure_docker_disk_usage() -> dict[str, object] | None:
    """Measure Docker image/container/volume disk usage via `docker system df`."""
    try:
        proc = subprocess.run(
            ["docker", "system", "df", "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    rows: list[dict[str, object]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return {"entries": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cloud 4090 preflight and vLLM launch helper.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/stage0_manifest.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--sub-model",
        default=os.getenv("COPATCH_VLLM_MODEL", "Qwen/Qwen3-8B-AWQ"),
        help="Local path or HF model ID for frozen Qwen3-8B-AWQ.",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--min-disk-gb", type=float, default=80.0)
    parser.add_argument("--min-vram-gb", type=float, default=24.0)
    args = parser.parse_args(argv)

    gpus, gpu_err = _probe_gpu()
    docker_ok, docker_info = _probe_docker()
    disk = shutil.disk_usage(args.data_dir)
    free_gb = round(disk.free / (1024**3), 2)

    manifest_ok = False
    manifest_summary: dict[str, object] | str = "not found"
    if args.manifest.exists():
        manifest = FrozenManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
        manifest_summary = verify_frozen_manifest(manifest)
        manifest_ok = True

    gpu_ok = bool(
        gpus
        and any(g.vllm_compatible and g.memory_total_mib >= args.min_vram_gb * 1024 for g in gpus)
    )
    disk_ok = free_gb >= args.min_disk_gb
    vllm_commands = {
        wave: shlex.join(
            build_vllm_command(
                model_path_or_id=args.sub_model,
                served_model_name=args.sub_model,
                wave=wave,
                port=args.port,
            )
        )
        for wave in ("wave1", "wave3", "wave4")
    }

    report = {
        "gpu_ok": gpu_ok,
        "gpu_error": gpu_err,
        "gpus": [asdict(g) for g in gpus],
        "docker_ok": docker_ok,
        "docker_info": docker_info,
        "docker_disk_usage": measure_docker_disk_usage() if docker_ok else None,
        "disk_free_gb": free_gb,
        "disk_ok": disk_ok,
        "manifest_ok": manifest_ok,
        "manifest_total_tasks": (
            manifest_summary["total_tasks"] if isinstance(manifest_summary, dict) else None
        ),
        "vllm_launch_commands": vllm_commands,
        "ready_for_stage2": bool(gpu_ok and docker_ok and disk_ok and manifest_ok),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready_for_stage2"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
