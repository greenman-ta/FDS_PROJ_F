"""Best-effort hardware evidence for the existing CPT execution segments."""

import importlib.metadata
import os
import platform
import shutil
import subprocess
from pathlib import Path

import torch


def memory_peaks(device):
    """Return allocator high-water marks in GiB; CPU has no GPU allocation."""
    if device.type != "cuda":
        return {"peak_allocated_gib": None, "peak_reserved_gib": None}
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def environment_record(device, directory):
    """Collect public runtime facts without installing packages or changing hardware."""
    versions = {}
    for name in ("torch", "flash-attn", "liger-kernel", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        ram = None
    disk = shutil.disk_usage(Path(directory))
    gpu = {"model": None, "uuid": None, "driver": None}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu.update(model=properties.name, uuid=str(getattr(properties, "uuid", "")) or None)
        try:
            command = ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader,nounits"]
            lines = subprocess.check_output(command, text=True, timeout=10).splitlines()
            for line in lines:
                uuid, driver = (part.strip() for part in line.split(",", 1))
                if (
                    gpu["uuid"] is not None
                    and gpu["uuid"].removeprefix("GPU-").lower() == uuid.removeprefix("GPU-").lower()
                ) or (gpu["uuid"] is None and len(lines) == 1):
                    gpu.update(uuid=uuid, driver=driver)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": versions, "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda, "gpu": gpu,
        "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
        "ram_bytes": ram, "storage_path": str(Path(directory).resolve()),
        "storage_total_bytes": disk.total, "storage_free_bytes": disk.free,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }
