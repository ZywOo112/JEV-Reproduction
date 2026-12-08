"""Typed decision records and the text rendered for token-length auditing."""

import json
import math
from hashlib import sha256
from numbers import Real

VERBALIZERS = ("false", "true", *"012345", *"ABCDEFGHIJKLMNOP")
PROMPT_PROTOCOL = "jev-text-v1"
DECISION_MARKER = "[decision]:"
REQUIRED_PROVENANCE = {
    "citation-control-v1": "original_documents_facts_and_claims; no_external_examples_or_results_used",
    "entity-alignment-control-v1": "original_catalog_records_aliases_and_policy; no_external_examples_or_results",
    "amount-extraction-control-v1": "original_invoice_documents; no_external_examples_or_model_outputs",
    "email-selection-control-v1": "original_reserved_domain_contacts; no_personal_data_or_external_examples",
    "phone-extraction-control-v1": "original_fictional_contacts; no_external_examples_benchmarks_or_model_outputs",
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def probability_vector(values, option_count):
    if not isinstance(values, list) or len(values) != option_count:
        raise ValueError("probability count must equal option count")
    if any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 <= value <= 1
        for value in values
    ):
        raise ValueError("probabilities must be finite numeric values in [0, 1]")
    if not math.isclose(math.fsum(values), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("probabilities must sum to 1")
    return [float(value) for value in values]


def nonempty_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def normalize_openjev(row, source, split, revision):
    """Normalize one of the reviewed standalone configs, preserving label origin."""
    if row["source"] != source or row["split"] != split:
        raise ValueError("row source or split differs from release manifest")
    metadata = json.loads(row["metadata_json"])
    provenance = metadata["provenance"]
    if (
        provenance["license"] != "CC0-1.0"
        or provenance["type"] != "synthetic"
        or provenance["generator_version"] != source
        or provenance["source_relation"] != REQUIRED_PROVENANCE[source]
    ):
        raise ValueError("row does not match the reviewed data provenance")

    kind = row["kind"]
    options = row["options"]
    if not isinstance(options, list):
        raise ValueError("options must be a list")
    options = [nonempty_text(option, "option") for option in options]
    if len(set(options)) != len(options):
        raise ValueError("option labels must be unique")
    values = None
    if kind == "noul":
        if options != ["no", "yes"]:
            raise ValueError("unexpected binary option order")
        options = list(VERBALIZERS[:2])
    elif kind == "score":
        values = metadata["score_values"]
        if source != "entity-alignment-control-v1" or values != [0, 1, 2] or len(options) != 3:
            raise ValueError("unreviewed ordinal scale")
    elif kind != "choice" or not 2 <= len(options) <= 16:
        raise ValueError("unknown decision type or invalid choice count")

    gold = probability_vector(row["target"], len(options))
    answer = gold.index(1.0) if gold.count(1.0) == 1 and gold.count(0.0) == len(gold) - 1 else None
    if answer is None:
        # Each reviewed artifact is documented as a rule-derived hard-label subset.
        raise ValueError("expected an independently generated one-hot reference")
    state = json.loads(row["state_json"])
    if not isinstance(state, dict) or not state:
        raise ValueError("reviewed Open-Jev State must be a nonempty object")
    canonical_json(state)
    return {
        "id": nonempty_text(row["id"], "id"),
        "group_id": nonempty_text(row["group_id"], "group_id"),
        "source": source,
        "source_revision": revision,
        "kind": kind,
        "state": state,
        "question": nonempty_text(row["question"], "question"),
        "options": options,
        "ordinal_values": values,
        "teacher_probabilities": None,
        "gold_distribution": gold,
        "hard_label": answer,
        "label_origin": "synthetic_programmatic_reference",
        "sample_weight": 1.0,
        "split": split,
    }


def render_prompt(record):
    state = record["state"]
    state = state if isinstance(state, str) else canonical_json(state)
    options = record["options"]
    if record["kind"] == "choice":
        options = [f"{letter}) {option}" for letter, option in zip(VERBALIZERS[8:], options, strict=False)]
    elif record["kind"] == "score" and record["ordinal_values"] is not None:
        if [str(v) for v in record["ordinal_values"]] != options:
            options = [f"{level}) {option}" for level, option in zip(record["ordinal_values"], options, strict=True)]
    return (
        f"[kind] {record['kind']}\n[state] {state}\n[question] {record['question']}\n[options]\n"
        + "\n".join(options)
        + f"\n{DECISION_MARKER}"
    )


def input_fingerprint(record, *, ignore_choice_order=False):
    options = record["options"]
    if ignore_choice_order and record["kind"] == "choice":
        options = sorted(options)
    payload = [record["kind"], record["state"], record["question"], options, record["ordinal_values"]]
    return sha256(canonical_json(payload).encode()).digest()
