# JEV-Reproduction

An independent reproduction of the structured decision architecture of AutoTrust’s JEV‑9B, using Qwen3.5‑9B and the Open‑Jev public benchmark. This repository contains the data preparation, training, inference, and evaluation code. Download the pinned backbone and run the recipe to train an adapter and decision head. [AutoTrust reference revision](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B/tree/7ac669b8fb476ba926491e3d1c39f9330d68dbed)

## Results

The reference run trained for 3 epochs on 58,416 examples (1,371 optimizer steps) and selected step 1,250 by validation loss over 2,021 examples. The table reports raw probabilities at temperature 1 against Open‑Jev’s programmatically generated reference labels. The OOD split is Open‑Jev’s held-out synthetic evaluation.

| Split | Correct / total | Accuracy | NLL |
| --- | ---: | ---: | ---: |
| Test | 6,827 / 6,827 | 100.0000% | 7.682e-7 |
| OOD | 15,669 / 17,840 | 87.8307% | 1.608 |

## Model and dataset

- Frozen Qwen3.5‑9B text backbone with NF4 double quantization, BF16 compute, and rank-16 LoRA (alpha 32, dropout 0.05).
- Independent FP32 decision head with 4,096 inputs and 24 outputs. Initial weights come from the original backbone's selected LM-head rows and the initial bias is zero. The model extracts the hidden state at the prompt’s decision marker and normalizes scores over the valid candidates.
- Noul uses `false` and `true`. Choice allocates slots for up to 16 options, and Score allocates six ordered slots. The training recipe uses hard-label cross-entropy and adds 0.5× ranked probability score to Score examples. The KL loss is available for supplied teacher distributions.
- Five original CC0 Open‑Jev configurations provide 89,200 examples over the upstream train, validation, calibration, test, and OOD splits. Choice examples cover 3–8 options, and Score examples use the 0–2 scale. [Pinned Open‑Jev data card](https://huggingface.co/datasets/ZefanCai/Open-Jev/blob/341d9338462da1cf56ba57519fb0f3f5258b825f/README.md) · [Data license](https://huggingface.co/datasets/ZefanCai/Open-Jev/blob/341d9338462da1cf56ba57519fb0f3f5258b825f/LICENSE-DATA)

## Reproduce

The reference run used one NVIDIA A800 80 GB under Slurm, Python 3.11.15, CUDA 13.0 and the versions in [requirements.txt](requirements.txt). Its accelerated attention stack used flash-linear-attention 0.5.2, causal-conv1d 1.6.2.post1, and Triton 3.7.1. Prepare your cluster’s Python environment with the CUDA 13.0 Torch build and matching wheels for that stack before running `python -m pip install -r requirements.txt`. Activate the environment before submitting, or set `JEV_PYTHON` to its Python binary.

From the repository root on a machine with approved Hugging Face access, prepare the data and check the pinned inputs. The model download can be skipped when `BASE` already points to the exact snapshot. [Pinned Qwen3.5‑9B snapshot](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

```bash
export PYTHONPATH="$PWD/src"
BASE="$PWD/models/Qwen3.5-9B"
DATA="$PWD/data/processed/openjev-341d933"

hf download Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "$BASE"
python scripts/data/fetch_openjev.py --output data/openjev-raw
python scripts/data/prepare_openjev.py \
  --raw data/openjev-raw --tokenizer "$BASE/tokenizer.json" --output "$DATA"
python scripts/hpc/check_environment.py \
  --base-model "$BASE" --data-dir "$DATA" --config configs/qlora.json
```

From the repository root on Slurm, submit the reference profile. Supply your site's partition, account, and QoS flags to `sbatch` as needed. For a short end-to-end check, use `configs/smoke.json` with its own output directories.

```bash
mkdir -p runs/train
sbatch --time=48:00:00 --output="$PWD/runs/%j.out" \
  scripts/slurm/reproduce.sbatch train \
  --base-model "$BASE" --data-dir "$DATA" --config configs/qlora.json \
  --profile configs/train.json --output-dir "$PWD/runs/train/checkpoints" \
  --results-dir "$PWD/runs/train/results"
```

After training, evaluate the checkpoint recorded in `best.json`. Evaluation writes a summary and per-split predictions and metrics under `runs/eval/`. A resumed training job takes `--resume /path/to/step-NNNNNN` and fresh output directories, with the original training profile, data, and environment.

```bash
CHECKPOINT="$(python -c 'import json; print(json.load(open("runs/train/checkpoints/best.json"))["checkpoint"])')"
sbatch --time=04:00:00 --output="$PWD/runs/%j.out" \
  scripts/slurm/reproduce.sbatch evaluate \
  --base-model "$BASE" --data-dir "$DATA" --checkpoint "$CHECKPOINT" \
  --output-dir "$PWD/runs/eval" --batch-size 2
```

Within a one-GPU Slurm allocation, the same model can score new records from its adapter, decision head, and checkpoint contract without restoring optimizer state.

```python
from jev.inference import load_for_inference, predict

model, collator = load_for_inference(base_path, checkpoint_path)
rows = [{
    "id": "demo",
    "kind": "choice",
    "state": {"message": "Please send the invoice to accounts@example.com."},
    "question": "Which address should receive the invoice?",
    "options": ["support@example.com", "accounts@example.com", "sales@example.com"],
}]
print(predict(model, collator, rows))
```

The CPU tests run with `PYTHONPATH=src python -m unittest discover -s tests -v`. Set `JEV_BASE_MODEL` and `JEV_DATA_DIR` to include the prepared-dataset checks when using paths other than the defaults above.

## License

Repository code is licensed under [Apache 2.0](LICENSE). The upstream model and dataset retain their respective licenses.
