import errno
import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from jev.batching import DecisionCollator, DecisionDataset, KINDS
from jev.checkpoint import (
    TrainingState, load_runtime, read_json, restore_checkpoint, save_checkpoint,
    save_runtime, verify_resume_contract,
)
from jev.losses import loss_terms, masked_distribution, model_scores
from jev.model import DecisionHead, attach_lora, original_head_rows
from jev.preflight import staged_training_data
from jev.trainer import Trainer, seed_all

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("JEV_BASE_MODEL", ROOT / "models/Qwen3.5-9B"))
DATA = Path(os.environ.get("JEV_DATA_DIR", ROOT / "data/processed/openjev-341d933"))
CONFIG = read_json(ROOT / "configs/qlora.json")
TINY_LORA = {**CONFIG["lora"], "r": 2, "lora_alpha": 4}


def tiny_model():
    from transformers.models.qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    config = Qwen3_5Config(
        text_config={"vocab_size": 64, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8,
                     "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
                     "linear_value_head_dim": 8, "layer_types": ["linear_attention", "full_attention"],
                     "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0, "use_cache": False},
        vision_config={"depth": 1, "hidden_size": 16, "out_hidden_size": 16, "intermediate_size": 32,
                       "num_heads": 2, "num_position_embeddings": 16},
        tie_word_embeddings=False,
    )
    with patch.multiple(qwen, FusedRMSNormGated=None, causal_conv1d_fn=None, causal_conv1d_update=None,
                        chunk_gated_delta_rule=None, fused_recurrent_gated_delta_rule=None):
        base = qwen.Qwen3_5ForConditionalGeneration(config)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return attach_lora(base, base.lm_head.weight[:24].detach().float().clone(), TINY_LORA)[0]


def collate_tiny(indices):
    kinds = torch.tensor([i % 3 for i in indices])
    slots = torch.tensor([[0, 1, 0], [8, 9, 10], [2, 3, 4]])[kinds]
    candidate_mask = torch.tensor([[True, True, False], [True, True, True], [True, True, True]])[kinds]
    return {
        "input_ids": torch.tensor([[5 + i, 8, 9 + i, 10, 0] for i in indices]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0]] * len(indices)),
        "decision_positions": torch.tensor([3] * len(indices)),
        "candidate_slots": slots,
        "candidate_mask": candidate_mask,
        "hard_labels": torch.tensor([i % 2 for i in indices]),
        "teacher_probs": torch.zeros((len(indices), 3)),
        "weights": torch.tensor([1.0 + (i % 2) for i in indices]),
        "kind_ids": kinds,
    }


class LossAndInitializationTests(unittest.TestCase):
    def test_staging_retries_io_and_isolates_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "shared"
            source.mkdir()
            for name in ("audit.json", "train.jsonl", "validation.jsonl", "test.jsonl"):
                (source / name).write_text(name)
            real_copy = shutil.copyfile
            attempts = []

            def intermittent(src, dst):
                attempts.append(src.name)
                if src.name == "validation.jsonl" and attempts.count(src.name) == 1:
                    raise OSError(errno.EIO, "synthetic shared I/O error")
                return real_copy(src, dst)

            with patch.dict("os.environ", {"JEV_CHECKPOINT_TMPDIR": tmp}), \
                    patch("jev.preflight.sleep"), patch("jev.preflight.shutil.copyfile", side_effect=intermittent):
                with staged_training_data(source) as local:
                    self.assertEqual(set(p.name for p in local.iterdir()),
                                     {"audit.json", "train.jsonl", "validation.jsonl"})
                    (source / "validation.jsonl").unlink()
                    self.assertEqual((local / "validation.jsonl").read_text(), "validation.jsonl")
                self.assertFalse(local.exists())
            self.assertEqual(attempts.count("validation.jsonl"), 2)

    def test_resume_requires_exact_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            saved = {"profile": {"profile": "train", "epochs": 3}, "data": {"sha256": "source"},
                     "release": None}
            (path / "contract.json").write_text(json.dumps(saved))
            self.assertEqual(verify_resume_contract(path, saved), saved)
            with self.assertRaisesRegex(ValueError, "contract"):
                verify_resume_contract(path, {**saved, "data": {"sha256": "mismatched"}})

    def test_original_rows_and_tied_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = (torch.arange(48).reshape(8, 6) * 0.25).to(torch.bfloat16)
            ids = [5, 1, 7]
            for tied, key in ((False, "lm_head.weight"), (True, "model.language_model.embed_tokens.weight")):
                (root / "config.json").write_text(json.dumps({
                    "tie_word_embeddings": tied, "text_config": {"hidden_size": 6, "vocab_size": 8},
                }))
                (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: "test.safetensors"}}))
                save_file({key: full}, root / "test.safetensors")
                rows, provenance = original_head_rows(root, ids)
                self.assertEqual(provenance["tied_fallback"], tied)
                head = DecisionHead(rows)
                hidden = torch.tensor([[1., 2., 3., 4., 5., 6.]])
                expected = (hidden @ full.float().T)[:, ids]
                torch.testing.assert_close(head(hidden), expected, atol=0, rtol=0)
                torch.testing.assert_close(head.proj.bias, torch.zeros(3), atol=0, rtol=0)
                self.assertEqual(head.proj.weight.dtype, torch.float32)
                with self.assertRaisesRegex(ValueError, "vocabulary"):
                    original_head_rows(root, [8])

    def test_mask_ce_kl_and_ranked_probability(self):
        logits = torch.tensor([[math.log(.2), math.log(.8), 100.],
                               [math.log(.2), math.log(.3), math.log(.5)]], requires_grad=True)
        batch = {"candidate_mask": torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool),
                 "kind_ids": torch.tensor([0, 2]), "hard_labels": torch.tensor([1, 2]),
                 "teacher_probs": torch.tensor([[0., 1., 0.], [.25, 0., .75]])}
        _, probs = masked_distribution(logits, batch["candidate_mask"])
        torch.testing.assert_close(probs, torch.tensor([[.2, .8, 0.], [.2, .3, .5]]))
        hard = loss_terms(logits, batch, "hard", .5)
        expected_rps = (.2**2 + .5**2) / 2
        torch.testing.assert_close(hard["primary"], torch.tensor([-math.log(.8), -math.log(.5)]))
        torch.testing.assert_close(hard["rps"], torch.tensor([0., expected_rps]))
        torch.testing.assert_close(hard["total"], torch.tensor([-math.log(.8), -math.log(.5) + .5 * expected_rps]))
        soft = loss_terms(logits, batch, "soft", .5)
        expected_kl = .25 * math.log(.25 / .2) + .75 * math.log(.75 / .5)
        expected_soft_rps = ((.2 - .25)**2 + (.5 - .25)**2) / 2
        torch.testing.assert_close(soft["primary"], torch.tensor([-math.log(.8), expected_kl]))
        torch.testing.assert_close(soft["total"], torch.tensor([-math.log(.8), expected_kl + .5 * expected_soft_rps]))
        (hard["total"][0] * 2 + hard["total"][1] + soft["total"].sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[0, 2].item(), 0)

    def test_sharded_optimizer_roundtrip_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp, patch("jev.checkpoint.RUNTIME_SHARD_BYTES", 1024):
            path = Path(tmp)
            original = {"optimizer": {"state": {0: {"exp_avg": torch.arange(3000.)}}}}
            save_runtime(path, original)
            manifest = read_json(path / "runtime.json")
            self.assertGreater(len(manifest["parts"]), 1)
            self.assertTrue(all(p["bytes"] <= 1024 for p in manifest["parts"]))
            self.assertTrue(torch.equal(load_runtime(path)["optimizer"]["state"][0]["exp_avg"],
                                        original["optimizer"]["state"][0]["exp_avg"]))
            legacy = path / "legacy"
            legacy.mkdir()
            torch.save(original, legacy / "runtime.pt")
            self.assertTrue(torch.equal(load_runtime(legacy)["optimizer"]["state"][0]["exp_avg"],
                                        original["optimizer"]["state"][0]["exp_avg"]))
            chunk = path / "runtime" / manifest["parts"][0]["file"]
            with chunk.open("r+b") as stream:
                first = stream.read(1)
                stream.seek(0)
                stream.write(bytes([first[0] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum differs"):
                load_runtime(path)


@unittest.skipUnless((DATA / "validation.jsonl").is_file() and (BASE / "tokenizer.json").is_file(),
                     "set JEV_BASE_MODEL and JEV_DATA_DIR to run with the pinned tokenizer and Open-Jev")
class PreparedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = DecisionDataset(DATA / "validation.jsonl", "validation", per_kind=1)
        cls.records = sorted((data[i] for i in range(len(data))), key=lambda r: KINDS.index(r["kind"]))

    def collator(self, mode="hard", side="right", length=2048):
        return DecisionCollator(BASE / "tokenizer.json", CONFIG["decision_head"], "<|endoftext|>", length, mode, side)

    def test_real_openjev_mixed_slot_order_and_padding(self):
        rows = [{**r, "question": r["question"] + "\n世界 🌍[decision]:"} if r["kind"] == "noul" else r
                for r in self.records]
        right = self.collator()(rows)
        left = self.collator(side="left")(rows)
        expected = [[0, 1], [8, 9, 10], [2, 3, 4]]
        for i in range(3):
            self.assertEqual(right["candidate_slots"][i][right["candidate_mask"][i]].tolist(), expected[i])
            self.assertEqual(right["decision_positions"][i].item(), right["attention_mask"][i].sum().item() - 1)
            self.assertEqual(left["decision_positions"][i].item(), left["input_ids"].shape[1] - 1)
            self.assertEqual(right["input_ids"][i, right["decision_positions"][i]].item(),
                             left["input_ids"][i, left["decision_positions"][i]].item())
        self.assertTrue((right["attention_mask"].sum(1) != right["input_ids"].shape[1]).any())

    def test_invalid_labels_soft_validation_and_overlength(self):
        record = self.records[0].copy()
        with self.assertRaisesRegex(ValueError, "missing teacher"):
            self.collator("soft")([record])
        record["teacher_probabilities"] = [1., 0.]
        record["hard_label"] = None
        batch = self.collator("soft")([record])
        self.assertEqual(batch["teacher_probs"].tolist(), [[1., 0.]])
        self.assertEqual(batch["hard_labels"].item(), -1)
        record["teacher_probabilities"] = [.3, .2]
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            self.collator("soft")([record])
        record.update(hard_label=2, teacher_probabilities=None)
        with self.assertRaisesRegex(ValueError, "hard label index"):
            self.collator()([record])
        with self.assertRaisesRegex(ValueError, "no truncation"):
            self.collator(length=8)(self.records)

    def test_split_protection(self):
        with self.assertRaises(ValueError):
            DecisionDataset(DATA / "calibration.jsonl", "calibration")
        dataset = DecisionDataset(DATA / "test.jsonl", "train")
        with self.assertRaisesRegex(ValueError, "expected train"):
            dataset[0]

    def test_read_real_selected_original_lm_rows(self):
        rows, source = original_head_rows(BASE, CONFIG["decision_head"]["verbalizer_ids"])
        self.assertEqual(rows.shape, (24, 4096))
        self.assertEqual(source["key"], "lm_head.weight")
        self.assertEqual(source["dtype"], "BF16")


class TinyTrainingTests(unittest.TestCase):
    def test_validation_io_failure_resumes_without_repeating_optimizer_step(self):
        profile = {**read_json(ROOT / "configs/smoke.json"), "epochs": 1, "max_steps": 2,
                   "gradient_accumulation_steps": 2, "save_every_steps": 1}
        contract = {"objective": {"mode": "hard", "rps_weight": .5}, "profile": profile}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def trainer(name):
                path = root / name
                path.mkdir()
                seed_all(42, cuda=False)
                return Trainer(tiny_model(), [0, 1, 2, 3], [0, 1, 2], collate_tiny, torch.device("cpu"),
                               profile, contract, path)

            first = trainer("first")
            with patch.object(first, "validate", side_effect=OSError(errno.EIO, "read failed")):
                with self.assertRaises(OSError):
                    first.fit()
            pending = first.output_dir / "step-000001"
            self.assertTrue(read_json(pending / "trainer_state.json")["validation_pending"])
            self.assertIsNone(read_json(pending / "validation.json"))
            resumed = trainer("resumed")
            with patch.object(resumed, "validate", wraps=resumed.validate) as validate:
                result, summary = resumed.fit(pending)
            self.assertEqual(validate.call_count, 2)
            self.assertEqual(summary["steps_this_run"], 1)
            self.assertEqual(summary["step"], 2)
            self.assertFalse(read_json(result / "trainer_state.json")["validation_pending"])
            events = [json.loads(line) for line in (resumed.output_dir / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual((events[0]["event"], events[0]["step"]), ("validation", 1))
            self.assertEqual([e["step"] for e in events if e["event"] == "train"], [2])

    def test_gradients_freeze_decision_route_and_original_generation(self):
        seed_all(11, cuda=False)
        model = tiny_model()
        base = model.language_model.get_base_model()
        frozen = base.model.language_model.embed_tokens.weight
        snapshot = frozen.detach().clone()
        batch = collate_tiny([0, 1, 2])
        def forbid_lm_head(*args):
            self.fail("decision training called the full-vocabulary LM head")
        handle = base.lm_head.register_forward_hook(forbid_lm_head)
        try:
            values = loss_terms(model_scores(model, batch), batch, "hard", .5)
            values["total"].mean().backward()
        finally:
            handle.remove()
        adapter, head = model.trainable_groups()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in adapter))
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad) for p in head))
        self.assertIsNone(frozen.grad)
        torch.testing.assert_close(frozen, snapshot)
        with torch.no_grad():
            next(p for name, p in model.named_parameters() if ".lora_B." in name).fill_(1.0)
        inputs = {"input_ids": torch.tensor([[5, 6, 7]]), "attention_mask": torch.ones((1, 3), dtype=torch.long),
                  "max_new_tokens": 1, "use_cache": False, "do_sample": False}
        self.assertEqual(model.generate_base(**inputs).shape, (1, 4))
        self.assertTrue(model.training)

    def test_resume_matches_uninterrupted_training_and_inference_weights(self):
        profile = {**read_json(ROOT / "configs/smoke.json"), "profile": "train", "epochs": 2, "max_steps": 4,
                   "gradient_accumulation_steps": 2, "save_every_steps": 2, "early_checkpoint_steps": [1]}
        contract = {"objective": {"mode": "hard", "rps_weight": .5}, "profile": profile,
                    "release": None}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def restart(name):
                path = root / name
                path.mkdir()
                seed_all(42, cuda=False)
                return Trainer(tiny_model(), list(range(5)), [0, 1, 2], collate_tiny, torch.device("cpu"),
                               profile, contract, path)
            full = restart("full")
            full_path, result = full.fit()
            first = restart("first")
            first_path, _ = first.fit(stop_after=2)
            self.assertIsNone(read_json(first_path.parent / "step-000001/validation.json"))
            self.assertTrue((first_path.parent / "step-000001/runtime.json").is_file())
            legacy_state = first_path / "trainer_state.json"
            saved_state = read_json(legacy_state)
            saved_state.pop("validation_pending")
            legacy_state.write_text(json.dumps(saved_state))
            resumed = restart("resumed")
            resumed_path, summary = resumed.fit(first_path)
            self.assertEqual(summary["steps_this_run"], 2)
            self.assertEqual(result["examples"], summary["examples"])
            self.assertEqual(full.state.cursor, resumed.state.cursor)
            self.assertEqual(full.scheduler.state_dict(), resumed.scheduler.state_dict())
            for (name, value), (other, restored) in zip(full.model.named_parameters(),
                                                       resumed.model.named_parameters(), strict=True):
                self.assertEqual(name, other)
                torch.testing.assert_close(value, restored, atol=0, rtol=0)
            self.assertTrue((resumed_path / "adapter/adapter_model.safetensors").exists())
            self.assertTrue((resumed_path / "decision_head.safetensors").exists())
            self.assertFalse((full_path / "model.safetensors").exists())
            fresh = restart("fresh")
            state = restore_checkpoint(resumed_path, fresh.model, fresh.optimizer, fresh.scheduler, contract, cuda=False)
            self.assertEqual(state.step, 4)
            self.assertTrue(fresh.optimizer.state)
            with self.assertRaisesRegex(ValueError, "contract"):
                restore_checkpoint(resumed_path, fresh.model, fresh.optimizer, fresh.scheduler, {}, cuda=False)

    def test_shared_storage_failure_preserves_published_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = tiny_model()
            optimizer = torch.optim.AdamW(model.trainable_groups()[0])
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
            save_checkpoint(root, model, optimizer, scheduler, TrainingState(), {}, None, cuda=False)
            with patch("jev.checkpoint.os.fsync", side_effect=[None, OSError(errno.EDQUOT, "quota exceeded")]):
                with self.assertRaises(OSError) as context:
                    save_checkpoint(root, model, optimizer, scheduler, TrainingState(step=1), {}, None, cuda=False)
            self.assertEqual(context.exception.errno, errno.EDQUOT)
            self.assertIn("shared storage", context.exception.__notes__[0])
            self.assertEqual(read_json(root / "latest.json"), {"checkpoint": "step-000000", "step": 0})
            self.assertFalse((root / "step-000001").exists())
            self.assertFalse(list(root.glob(".checkpoint-*")))


if __name__ == "__main__":
    unittest.main()
