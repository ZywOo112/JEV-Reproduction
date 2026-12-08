"""Publish complete, adapter-only checkpoints at optimizer step boundaries."""

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

RUNTIME_SHARD_BYTES = 64 * 1024 * 1024
RUNTIME_FORMAT = "jev-runtime-shards-v1"


@dataclass
class TrainingState:
    step: int = 0
    epoch: int = 0
    cursor: int = 0
    examples: int = 0
    tokens: int = 0
    elapsed_seconds: float = 0.0
    best_loss: float | None = None
    best_checkpoint: str | None = None
    validation_pending: bool = False


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_components(model, checkpoint):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    checkpoint = Path(checkpoint)
    adapter_file = checkpoint / "adapter/adapter_model.safetensors"
    adapter = load_file(adapter_file)
    active = model.language_model
    expected = get_peft_model_state_dict(active, save_embedding_layers=False)
    if adapter.keys() != expected.keys() or any(adapter[k].shape != expected[k].shape for k in adapter):
        raise ValueError("checkpoint adapter keys or shapes differ from the injected model")
    result = set_peft_model_state_dict(active, adapter)
    if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
        raise ValueError(f"checkpoint adapter failed to restore: {result}")
    head = load_file(checkpoint / "decision_head.safetensors")
    if any(tensor.dtype != torch.float32 for tensor in head.values()):
        raise ValueError("checkpoint decision head must be FP32")
    model.head.load_state_dict(head, strict=True)


def save_runtime(stage, state):
    """Serialize on scratch, then publish small, verifiable files to shared storage."""
    with TemporaryDirectory(dir=os.environ.get("JEV_CHECKPOINT_TMPDIR"), prefix="jev-runtime-") as scratch:
        packed = Path(scratch) / "runtime.pt"
        try:
            with packed.open("wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
        except (OSError, RuntimeError) as error:
            raise RuntimeError(f"checkpoint serialization on scratch {scratch} failed: {error}") from error

        paths = stage / "runtime"
        paths.mkdir()
        parts = []
        with packed.open("rb") as stream:
            while block := stream.read(RUNTIME_SHARD_BYTES):
                name = f"part-{len(parts):04d}.bin"
                path = paths / name
                try:
                    with path.open("xb") as sink:
                        if sink.write(block) != len(block):
                            raise OSError(f"short write to {path}")
                        sink.flush()
                        os.fsync(sink.fileno())
                except OSError as error:
                    error.add_note(f"checkpoint publication failed on shared storage: {path}")
                    raise
                parts.append({"file": name, "bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()})
        write_json(stage / "runtime.json", {"format": RUNTIME_FORMAT, "bytes": packed.stat().st_size, "parts": parts})


def load_runtime(checkpoint):
    index = checkpoint / "runtime.json"
    if not index.is_file():
        return torch.load(checkpoint / "runtime.pt", map_location="cpu", weights_only=True)
    manifest = read_json(index)
    parts = manifest["parts"]
    if manifest["format"] != RUNTIME_FORMAT or not parts:
        raise ValueError(f"invalid checkpoint runtime manifest: {index}")
    with TemporaryDirectory(dir=os.environ.get("JEV_CHECKPOINT_TMPDIR"), prefix="jev-runtime-") as scratch:
        packed = Path(scratch) / "runtime.pt"
        written = 0
        with packed.open("wb") as stream:
            for i, part in enumerate(parts):
                name = f"part-{i:04d}.bin"
                path = checkpoint / "runtime" / name
                if part["file"] != name or not 0 < part["bytes"] <= RUNTIME_SHARD_BYTES:
                    raise ValueError(f"invalid checkpoint runtime shard descriptor: {part}")
                if path.stat().st_size != part["bytes"]:
                    raise ValueError(f"checkpoint runtime shard size differs: {path}")
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != part["sha256"]:
                    raise ValueError(f"checkpoint runtime shard checksum differs: {path}")
                written += stream.write(data)
        if written != manifest["bytes"]:
            raise ValueError(f"checkpoint runtime total size differs: {index}")
        return torch.load(packed, map_location="cpu", weights_only=True)


def save_checkpoint(root, model, optimizer, scheduler, state, contract, validation, *, cuda):
    root = Path(root)
    path = root / f"step-{state.step:06d}"
    if path.exists():
        raise FileExistsError(f"checkpoint already exists: {path}")
    with TemporaryDirectory(dir=root, prefix=".checkpoint-") as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        model.language_model.save_pretrained(stage / "adapter", safe_serialization=True, save_embedding_layers=False)
        save_file({key: value.detach().cpu().contiguous() for key, value in model.head.state_dict().items()},
                  stage / "decision_head.safetensors")
        write_json(stage / "contract.json", contract)
        write_json(stage / "trainer_state.json", asdict(state))
        write_json(stage / "validation.json", validation)
        save_runtime(stage, {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "cuda_rng": torch.cuda.get_rng_state(0) if cuda else None,
        })
        stage.rename(path)
    write_json(root / "latest.json", {"checkpoint": path.name, "step": state.step})
    return path


def verify_resume_contract(path, contract):
    saved = read_json(Path(path) / "contract.json")
    if saved == contract:
        return saved
    raise ValueError("checkpoint run contract differs from the requested model, data, or training schedule")


def restore_checkpoint(path, model, optimizer, scheduler, contract, *, cuda):
    path = Path(path)
    verify_resume_contract(path, contract)
    state = TrainingState(**read_json(path / "trainer_state.json"))
    runtime = load_runtime(path)
    if (runtime["cuda_rng"] is not None) != cuda:
        raise ValueError("checkpoint RNG device differs from the requested training device")
    if state.step != runtime["scheduler"]["last_epoch"]:
        raise ValueError("checkpoint optimizer step and scheduler disagree")
    load_components(model, path)
    optimizer.load_state_dict(runtime["optimizer"])
    scheduler.load_state_dict(runtime["scheduler"])
    torch.set_rng_state(runtime["torch_rng"])
    random.setstate(runtime["python_rng"])
    if cuda:
        torch.cuda.set_rng_state(runtime["cuda_rng"], 0)
    return state
