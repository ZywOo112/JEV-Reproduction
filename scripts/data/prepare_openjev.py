"""Build auditable JSONL splits from the reviewed Open-Jev release files."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow
import pyarrow.parquet as parquet
import tokenizers
from tokenizers import Tokenizer

from fetch_openjev import REPO, REVISION, SPLITS, fingerprint, selected_files
from jev.data import (
    PROMPT_PROTOCOL,
    VERBALIZERS,
    canonical_json,
    input_fingerprint,
    normalize_openjev,
    render_prompt,
)

COLUMNS = ("id", "group_id", "source", "split", "kind", "question", "options", "target", "state_json", "metadata_json")


def length_summary(lengths):
    ordered = sorted(lengths)
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": ordered[math.ceil(len(ordered) * 0.50) - 1],
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1],
        "p99": ordered[math.ceil(len(ordered) * 0.99) - 1],
        "max": ordered[-1],
        "over_2048": sum(n > 2048 for n in ordered),
        "over_4096": sum(n > 4096 for n in ordered),
    }


def check_leakage(record, seen):
    sample_id, group_id, split = record["id"], record["group_id"], record["split"]
    if sample_id in seen["id"]:
        raise ValueError(f"duplicate sample ID: {sample_id}")
    seen["id"][sample_id] = split
    if seen["group"].setdefault(group_id, split) != split:
        raise ValueError(f"group appears in multiple splits: {group_id}")
    for mode, ignore_order in (("ordered", False), ("permuted_choice", True)):
        signature = input_fingerprint(record, ignore_choice_order=ignore_order)
        previous_split = seen[mode].setdefault(signature, split)
        if previous_split != split:
            raise ValueError(f"{mode} duplicate appears in {previous_split} and {split}: {sample_id}")


def prepare(raw, tokenizer_path, output):
    manifest_path = raw / "export-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = [tokenizer.encode(item, add_special_tokens=False).ids for item in VERBALIZERS]
    if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != len(VERBALIZERS):
        raise ValueError("expected distinct single-token Qwen verbalizers")

    counts = Counter()
    option_counts = defaultdict(Counter)
    groups_per_split = defaultdict(set)
    lengths = defaultdict(list)
    source_counts = defaultdict(Counter)
    inputs = {}
    seen = defaultdict(dict)
    nrows = 0

    for split in SPLITS:
        (output / f"{split}.jsonl").touch(exist_ok=False)
    for source, split, relative, entry in selected_files(manifest):
        path = raw / relative
        actual = fingerprint(path)
        if actual != manifest["published_files"][relative]:
            raise ValueError(f"invalid source fingerprint: {relative}")
        inputs[relative] = actual
        source_file = parquet.ParquetFile(path)
        kind_counts = Counter()
        with (output / f"{split}.jsonl").open("a", encoding="utf-8", newline="\n") as sink:
            for batch in source_file.iter_batches(batch_size=512, columns=COLUMNS):
                records = []
                for row in batch.to_pylist():
                    try:
                        record = normalize_openjev(row, source, split, REVISION)
                    except (KeyError, ValueError, TypeError) as error:
                        raise ValueError(f"{relative}, sample {row.get('id')}: {error}") from error
                    check_leakage(record, seen)
                    kind_counts[record["kind"]] += 1
                    groups_per_split[split].add(record["group_id"])
                    option_counts[record["kind"]][len(record["options"])] += 1
                    records.append(record)
                prompts = [render_prompt(record) for record in records]
                encoded = tokenizer.encode_batch(prompts, add_special_tokens=False)
                for record, encoding in zip(records, encoded, strict=True):
                    size = len(encoding.ids)
                    lengths[split].append(size)
                    lengths["all"].append(size)
                    sink.write(canonical_json(record) + "\n")
        if dict(kind_counts) != entry["kinds"] or kind_counts.total() != entry["count"]:
            raise ValueError(f"observed split counts differ from manifest: {relative}")
        nrows += kind_counts.total()
        counts.update(kind_counts)
        source_counts[source][split] = kind_counts.total()

    stats = {
        "schema": "jev-typed-decision-v1",
        "prompt_protocol": PROMPT_PROTOCOL,
        "source_repository": REPO,
        "source_revision": REVISION,
        "upstream_manifest": fingerprint(manifest_path),
        "tokenizer": fingerprint(tokenizer_path),
        "verbalizer_ids": [item[0] for item in ids],
        "versions": {"pyarrow": pyarrow.__version__, "tokenizers": tokenizers.__version__},
        "rows": nrows,
        "source_splits": source_counts,
        "kinds": counts,
        "candidate_counts": option_counts,
        "label_counts": {"one_hot_reference": nrows, "teacher": 0, "uniform": 0, "invalid": 0},
        "groups_by_split": {split: len(groups_per_split[split]) for split in SPLITS},
        "tokens": {name: length_summary(values) for name, values in lengths.items()},
        "leakage": {
            "duplicate_ids": 0,
            "cross_split_groups": 0,
            "cross_split_ordered_inputs": 0,
            "cross_split_inputs_ignoring_choice_order": 0,
            "within_split_duplicate_input_rows": nrows - len(seen["ordered"]),
            "within_split_duplicate_rows_ignoring_choice_order": nrows - len(seen["permuted_choice"]),
        },
        "input_files": inputs,
        "output_files": {f"{split}.jsonl": fingerprint(output / f"{split}.jsonl") for split in SPLITS},
    }
    (output / "audit.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / args.output.name
        staged.mkdir()
        result = prepare(args.raw, args.tokenizer, staged)
        if args.output.exists():
            if {p.name for p in staged.iterdir()} != {p.name for p in args.output.iterdir()}:
                raise ValueError("existing output has a different layout")
            if any(fingerprint(p) != fingerprint(args.output / p.name) for p in staged.iterdir()):
                raise ValueError("existing output differs, use a new versioned destination")
        else:
            staged.rename(args.output)
        print(f"{result['rows']} verified rows: {args.output}")


if __name__ == "__main__":
    main()
