import json
import unittest

from jev.data import REQUIRED_PROVENANCE, input_fingerprint, normalize_openjev, probability_vector, render_prompt


def row(source, kind, options, target, **metadata):
    metadata["provenance"] = {
        "license": "CC0-1.0",
        "type": "synthetic",
        "generator_version": source,
        "source_relation": REQUIRED_PROVENANCE[source],
    }
    return {
        "id": "row-1",
        "group_id": "group-1",
        "source": source,
        "split": "calibration",
        "kind": kind,
        "options": options,
        "target": target,
        "state_json": '{"policy":"Visible reference rules"}',
        "question": "What is the decision?",
        "metadata_json": json.dumps(metadata),
    }


class DecisionDataTests(unittest.TestCase):
    source = "entity-alignment-control-v1"

    def normalize(self, raw):
        return normalize_openjev(raw, raw["source"], "calibration", "revision")

    def test_noul_preserves_binary_target_order(self):
        record = self.normalize(row(self.source, "noul", ["no", "yes"], [0, 1]))
        self.assertEqual(record["options"], ["false", "true"])
        self.assertEqual(record["hard_label"], 1)
        self.assertEqual(record["split"], "calibration")
        self.assertIsNone(record["teacher_probabilities"])
        self.assertTrue(render_prompt(record).endswith("false\ntrue\n[decision]:"))

    def test_score_preserves_order_and_descriptions(self):
        raw = row(self.source, "score", ["Distinct", "Review", "Merge"], [0, 1, 0], score_values=[0, 1, 2])
        record = self.normalize(raw)
        self.assertEqual(record["ordinal_values"], [0, 1, 2])
        self.assertTrue(render_prompt(record).endswith("0) Distinct\n1) Review\n2) Merge\n[decision]:"))

    def test_probability_checks(self):
        for vector in ([1], [0.2, 0.2], [1, -1], [float("nan"), 1], [True, False]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                probability_vector(vector, 2)

    def test_uniform_or_missing_reference_is_rejected(self):
        raw = row(self.source, "noul", ["no", "yes"], [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "one-hot"):
            self.normalize(raw)
        del raw["target"]
        with self.assertRaises(KeyError):
            self.normalize(raw)

    def test_unreviewed_provenance_is_rejected(self):
        raw = row(self.source, "noul", ["no", "yes"], [0, 1])
        metadata = json.loads(raw["metadata_json"])
        metadata["provenance"]["source_relation"] = "external_teacher"
        raw["metadata_json"] = json.dumps(metadata)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.normalize(raw)

    def test_choice_leakage_fingerprint_can_ignore_order(self):
        source = "citation-control-v1"
        a = self.normalize(row(source, "choice", ["A", "B", "C"], [0, 1, 0]))
        b = self.normalize(row(source, "choice", ["C", "A", "B"], [0, 0, 1]))
        self.assertNotEqual(input_fingerprint(a), input_fingerprint(b))
        self.assertEqual(input_fingerprint(a, ignore_choice_order=True), input_fingerprint(b, ignore_choice_order=True))


if __name__ == "__main__":
    unittest.main()
