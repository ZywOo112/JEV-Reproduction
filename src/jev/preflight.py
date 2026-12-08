"""Read-only provenance and compatibility checks for the installed HPC bundle."""

import errno
import hashlib
import json
import os
import shutil
import socket
import sys
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

PINNED_VERSIONS = {
    "torch": "2.13.0", "transformers": "5.7.0", "peft": "0.18.1",
    "bitsandbytes": "0.49.2", "accelerate": "1.11.0", "safetensors": "0.8.0", "tokenizers": "0.22.2",
}
BASE_FILES = {
    "config.json": "config_sha256",
    "model.safetensors.index.json": "model_index_sha256",
    "tokenizer.json": "tokenizer_sha256",
}
TRAIN_FILES = ("train.jsonl", "validation.jsonl")


@contextmanager
def staged_training_data(data_dir):
    """Copy only the approved training inputs before opening the backbone."""
    scratch = os.environ.get("JEV_CHECKPOINT_TMPDIR", "/tmp")
    retryable = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}
    with TemporaryDirectory(dir=scratch, prefix="jev-data-") as directory:
        local = Path(directory)
        for name in ("audit.json", *TRAIN_FILES):
            source = Path(data_dir) / name
            for delay in (1, 3, None):
                try:
                    shutil.copyfile(source, local / name)
                    break
                except OSError as error:
                    if error.errno not in retryable or delay is None:
                        error.add_note(f"could not stage training input {source} in node scratch {scratch}")
                        raise
                    print(f"Retrying transfer to node scratch for {source}: {error}", file=sys.stderr, flush=True)
                    sleep(delay)
        yield local


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_release(root):
    root = Path(root).resolve()
    path = root / "RELEASE_MANIFEST.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text())
    for name, metadata in manifest["files"].items():
        file = root / name
        if (not file.resolve().is_relative_to(root) or not file.is_file()
                or file.stat().st_size != metadata["bytes"] or sha256_file(file) != metadata["sha256"]):
            raise ValueError(f"release file differs from manifest: {name}")
    return {"name": manifest["release"], "sha256": sha256_file(path), "verified_files": len(manifest["files"])}


def verify_base(base_dir, configuration):
    base_dir = Path(base_dir)
    hashes = {name: sha256_file(base_dir / name) for name in BASE_FILES}
    if any(hashes[name] != configuration[key] for name, key in BASE_FILES.items()):
        raise ValueError("base model config, safetensors index, or tokenizer SHA-256 differs from the pinned Qwen")
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())
    files = {}
    for name in sorted(set(index["weight_map"].values())):
        if Path(name).name != name:
            raise ValueError(f"unexpected base safetensors shard name: {name}")
        file = base_dir / name
        if not file.is_file() or not os.access(file, os.R_OK) or file.stat().st_size <= 0:
            raise ValueError(f"original shard is missing, empty or unreadable: {file}")
        files[name] = file.stat().st_size
    pad_token = json.loads((base_dir / "tokenizer_config.json").read_text())["pad_token"]
    return {"path": str(base_dir.resolve()), "hashes": hashes, "shards": files, "pad_token": pad_token}


def verify_dataset(data_dir, configuration, *, full):
    data_dir = Path(data_dir)
    path = data_dir / "audit.json"
    audit_sha = sha256_file(path)
    if audit_sha != configuration["dataset"]["audit_sha256"]:
        raise ValueError("dataset audit SHA-256 differs from the authorized release")
    audit = json.loads(path.read_text())
    if (
        audit["schema"] != configuration["dataset"]["schema"]
        or audit["source_revision"] != configuration["dataset"]["source_revision"]
        or audit["prompt_protocol"] != configuration["decision_head"]["prompt_protocol"]
        or audit["tokenizer"]["sha256"] != configuration["backbone"]["tokenizer_sha256"]
    ):
        raise ValueError("dataset audit or tokenizer does not match the training contract")
    for name in TRAIN_FILES:
        file = data_dir / name
        expected = audit["output_files"][name]
        if not file.is_file() or not os.access(file, os.R_OK) or file.stat().st_size != expected["bytes"]:
            raise ValueError(f"missing, unreadable or truncated training split: {file}")
        if full and sha256_file(file) != expected["sha256"]:
            raise ValueError(f"training split SHA-256 differs from the release: {file}")
    return {"path": str(data_dir.resolve()), "audit_sha256": audit_sha,
            "source_revision": audit["source_revision"], "verified_full_hashes": full,
            "files": {name: audit["output_files"][name] for name in TRAIN_FILES}}


def package_versions():
    current = {}
    for name in (*PINNED_VERSIONS, "flash-linear-attention", "causal-conv1d", "triton"):
        try:
            current[name] = version(name)
        except PackageNotFoundError:
            current[name] = None
    mismatches = {
        name: {"expected": expected, "installed": current[name]}
        for name, expected in PINNED_VERSIONS.items()
        if (current[name] or "").split("+")[0] != expected
    }
    return current, mismatches


def gpu_details():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("CUDA verification requires an allocated Slurm job")
    import bitsandbytes
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    if torch.cuda.device_count() != 1 or torch.version.cuda != "13.0":
        raise RuntimeError("expected one visible CUDA GPU and the CUDA 13.0 Torch build")
    gpu = torch.cuda.get_device_properties(0)
    if "A800" not in gpu.name or gpu.total_memory < 75 * (1 << 30) or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"expected one BF16 A800 80 GB, received {gpu.name} ({gpu.total_memory} bytes)")
    return {"name": gpu.name, "bytes": gpu.total_memory, "compute_capability": [gpu.major, gpu.minor],
            "torch_cuda": torch.version.cuda, "bitsandbytes": bitsandbytes.__version__,
            "model_class": Qwen3_5ForConditionalGeneration.__name__}


def inspect(base_dir, data_dir, configuration, *, gpu=False):
    versions, mismatches = package_versions()
    if sys.version_info[:2] != (3, 11):
        mismatches["python"] = {"expected": "3.11", "installed": sys.version.split()[0]}
    return {
        "host": socket.gethostname(), "python": sys.version.split()[0], "executable": sys.executable,
        "release": verify_release(Path(__file__).resolve().parents[2]),
        "packages": versions, "version_mismatches": mismatches,
        "base": verify_base(base_dir, configuration["backbone"]),
        "data": verify_dataset(data_dir, configuration, full=gpu),
        "gpu": gpu_details() if gpu and not mismatches else None,
    }
