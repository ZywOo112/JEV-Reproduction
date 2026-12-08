"""Split-checked JSONL access, prompt encoding, and mixed decision batches."""

import json
import math
from collections import Counter
from numbers import Real
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset

from .data import DECISION_MARKER, PROMPT_PROTOCOL, VERBALIZERS, nonempty_text, probability_vector, render_prompt

KINDS = ("noul", "choice", "score")


class DecisionDataset(Dataset):
    def __init__(self, path, split, per_kind=None):
        if split not in {"train", "validation"}:
            raise ValueError(f"training entrypoint does not consume {split!r}")
        self.path = Path(path)
        self.split = split
        self.offsets = []
        counts = Counter()
        with self.path.open("rb") as source:
            while line := source.readline():
                offset = source.tell() - len(line)
                if per_kind is not None:
                    row = json.loads(line)
                    self.check_split(row)
                    kind = row.get("kind")
                    if kind not in KINDS:
                        raise ValueError(f"unknown task {kind!r} at {self.path}:{offset}")
                    if counts[kind] >= per_kind:
                        continue
                    counts[kind] += 1
                self.offsets.append(offset)
                if per_kind is not None and all(counts[kind] == per_kind for kind in KINDS):
                    break
        if not self.offsets or (per_kind is not None and any(counts[k] != per_kind for k in KINDS)):
            raise ValueError(f"insufficient {split} rows for the requested task coverage")

    def check_split(self, record):
        if record.get("split") != self.split:
            raise ValueError(f"{self.path}: {record.get('id')!r} has split {record.get('split')!r}, expected {self.split}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as source:
            source.seek(self.offsets[index])
            record = json.loads(source.readline())
        self.check_split(record)
        return record


class DecisionCollator:
    def __init__(self, tokenizer_path, head_config, pad_token, max_length, mode, padding_side="right"):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.pad_id = self.tokenizer.token_to_id(pad_token)
        if self.pad_id is None:
            raise ValueError(f"unknown pad token {pad_token!r}")
        self.ranges = head_config["slot_ranges"]
        verbalizers = head_config["verbalizers"]
        if head_config["prompt_protocol"] != PROMPT_PROTOCOL or tuple(verbalizers) != VERBALIZERS:
            raise ValueError("decision configuration does not match this prompt protocol")
        if set(self.ranges) != set(KINDS):
            raise ValueError("decision configuration has invalid task names")
        ranges = sorted(self.ranges.values())
        slots = [slot for lo, hi in ranges for slot in range(lo, hi)]
        if slots != list(range(len(verbalizers))) or len(slots) != head_config["num_slots"]:
            raise ValueError("invalid decision slot partition")
        if self.ranges != {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]}:
            raise ValueError("slot order differs from the pinned verbalizer order")
        encodings = [self.tokenizer.encode(text, add_special_tokens=False).ids for text in verbalizers]
        if encodings != [[index] for index in head_config["verbalizer_ids"]]:
            raise ValueError("original tokenizer verbalizer IDs do not match")
        if mode not in {"hard", "soft", "predict"} or padding_side not in {"left", "right"} or max_length < 1:
            raise ValueError("invalid collator objective, padding side, or maximum length")
        self.max_length = max_length
        self.mode = mode
        self.padding_side = padding_side

    def validate_record(self, record):
        kind = record["kind"]
        if kind not in KINDS:
            raise ValueError(f"unsupported decision type {kind!r}")
        lo, hi = self.ranges[kind]
        options = record["options"]
        if not isinstance(options, list) or not 2 <= len(options) <= hi - lo:
            raise ValueError("invalid number of candidate options")
        if len({nonempty_text(option, "option") for option in options}) != len(options):
            raise ValueError("duplicate candidate labels")
        nonempty_text(record["question"], "question")
        if kind == "noul" and options != ["false", "true"]:
            raise ValueError("Noul requires ordered false and true options")
        values = record.get("ordinal_values")
        if kind == "score" and (
            not isinstance(values, list) or len(values) != len(options)
            or any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in values)
            or any(a >= b for a, b in zip(values, values[1:]))
        ):
            raise ValueError("Score requires strictly increasing finite ordinal values")
        weight = record.get("sample_weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, Real) or not 1e-20 <= weight <= 1e20:
            raise ValueError("sample_weight must be positive with representable FP32 magnitude")
        hard = record.get("hard_label")
        if hard is not None and (type(hard) is not int or not 0 <= hard < len(options)):
            raise ValueError("invalid hard label index")
        if self.mode == "hard" and hard is None:
            raise ValueError("missing hard label")
        teacher = record.get("teacher_probabilities")
        if teacher is not None:
            teacher = probability_vector(teacher, len(options))
        elif self.mode == "soft":
            raise ValueError("missing teacher probabilities in soft mode")
        return list(range(lo, lo + len(options))), float(weight), hard, teacher

    def __call__(self, records):
        if not records:
            raise ValueError("cannot collate an empty batch")
        validated, prompts = [], []
        for record in records:
            try:
                validated.append(self.validate_record(record))
                prompts.append(render_prompt(record))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{record.get('id', '<unknown>')}: {error}") from error
        encodings = self.tokenizer.encode_batch(prompts, add_special_tokens=False)
        lengths = [len(e.ids) for e in encodings]
        for record, length in zip(records, lengths, strict=True):
            if length > self.max_length:
                raise ValueError(f"{record.get('id')}: prompt length {length} exceeds {self.max_length}; no truncation")

        shape = (len(records), max(lengths))
        ids = torch.full(shape, self.pad_id, dtype=torch.long)
        attention = torch.zeros(shape, dtype=torch.long)
        positions = torch.empty(len(records), dtype=torch.long)
        candidate_shape = (len(records), max(len(item[0]) for item in validated))
        slots = torch.zeros(candidate_shape, dtype=torch.long)
        mask = torch.zeros(candidate_shape, dtype=torch.bool)
        teacher_rows = torch.zeros(candidate_shape)
        for i, (prompt, encoding, (active, _, _, teacher)) in enumerate(zip(prompts, encodings, validated, strict=True)):
            marker = len(prompt) - 1
            covered = [j for j, (start, end) in enumerate(encoding.offsets) if start <= marker < end]
            if not prompt.endswith(DECISION_MARKER) or len(covered) != 1:
                raise ValueError(f"{records[i].get('id')}: tokenizer did not resolve the decision marker")
            offset = shape[1] - lengths[i] if self.padding_side == "left" else 0
            end = offset + lengths[i]
            ids[i, offset:end] = torch.tensor(encoding.ids)
            attention[i, offset:end] = 1
            positions[i] = offset + covered[0]
            slots[i, :len(active)] = torch.tensor(active)
            mask[i, :len(active)] = True
            if teacher is not None:
                teacher_rows[i, :len(active)] = torch.tensor(teacher)
        return {
            "input_ids": ids,
            "attention_mask": attention,
            "decision_positions": positions,
            "candidate_slots": slots,
            "candidate_mask": mask,
            "hard_labels": torch.tensor([item[2] if item[2] is not None else -1 for item in validated]),
            "teacher_probs": teacher_rows,
            "weights": torch.tensor([item[1] for item in validated]),
            "kind_ids": torch.tensor([KINDS.index(r["kind"]) for r in records]),
        }
