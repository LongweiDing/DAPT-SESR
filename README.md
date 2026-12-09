# Underwater Image Enhancement and Super-Resolution

## Dual Attention and Cross Physical-Guided Transformers for Simultaneous Enhancement and Super-Resolution of Underwater Imagery

Paper:
- *Dual attention and cross physical-guided Transformers for simultaneous enhancement and super-resolution of underwater imagery*
- Published in **Displays (Elsevier)**

Related publication:
- https://www.sciencedirect.com/science/article/pii/S0141938225001623

---

# Overview

This repository provides the official implementation for:

- Underwater Image Enhancement (UIE)
- Joint Underwater Enhancement + Super-Resolution (Enh + SR)

The framework is based on:

- Dual Attention mechanisms
- Cross Physical-Guided Transformers
- Multi-task enhancement and super-resolution learning

---

---

# Quick Start

Use Python 3.10 or newer and install dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Use matching PyTorch and torchvision builds. All four scripts accept --device.
The default auto selects CUDA, then Apple MPS, then CPU. Use --device mps to
select the Apple GPU explicitly or --device cpu to run on CPU.
For CUDA training, --gpu 0 1 selects the visible cards.

Pass --no-resume when training from scratch. If W&B logging is enabled,
authenticate with wandb login or pass --no-wandb to disable logging.


## 1. Underwater Image Enhancement

Paired datasets use matching image filenames in `input/`, `target/`, and
`input_TM/`. The enhancement model expects a single-channel transmission map.
For unpaired inference or metrics, enhancement uses `input/` and `input_TM/`,
while enhancement + super-resolution only requires `input/`.

### Training

```bash
python scripts/enh_train.py \
    --train-dir <train_data> \
    --val-dir <val_data> \
    --save-dir UIE/checkpoints \
    --model-name Entire_LSUI
```

### Evaluation

```bash
python scripts/enh_eval.py \
    --mode eval \
    --test-dir <test_data> \
    --test-save-dir UIE/checkpoints \
    --model-name Entire_LSUI
```
---

# Convenience Launchers
## Linux

```bash
bash run_tasks.sh enh_eval --mode infer
bash run_tasks.sh enh_sr_eval --scale 2
```

---

# Configuration

Before the first run, please edit the default dataset paths in:

```text
run_tasks.bat
run_tasks.sh
```

Typical configuration:

```bash
TRAIN_DIR=/path/to/train
VAL_DIR=/path/to/val
TEST_DIR=/path/to/test
```

---

# Arguments

| Argument | Description |
|---|---|
| `--train-dir` | Training dataset directory |
| `--val-dir` | Validation dataset directory |
| `--test-dir` | Testing dataset directory |
| `--save-dir` | Directory for saving checkpoints |
| `--test-save-dir` | Directory for loading checkpoints during evaluation |
| `--model-name` | Model architecture name |
| `--mode` | `eval` for paired evaluation, `infer` for inference, metric for unpaired UCIQE/UIQM |

---

# Citation

If you find this work useful, please consider citing the paper.

```bibtex
@article{ding2025dual,
  title={Dual attention and cross physical-guided Transformers for simultaneous enhancement and super-resolution of underwater imagery},
  author={Ding, Longwei and Xu, Haiyong and Jiang, Gangyi and Yu, Mei and Chen, Yeyao and Luo, Ting and Ruan, Weiting},
  journal={Displays},
  volume={90},
  pages={103125},
  year={2025},
  publisher={Elsevier}
}
```

---

