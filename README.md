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

# Project Structure

```text
scripts/
├── enh_train.py          # UIE training
├── enh_eval.py           # UIE evaluation / inference
├── enh_sr_train.py       # Joint Enh + SR training
├── enh_sr_eval.py        # Joint Enh + SR evaluation / inference

UIE/checkpoints/          # Enhancement checkpoints
SR/checkpoints/           # Enhancement + SR checkpoints
```

---

# Quick Start

## 1. Underwater Image Enhancement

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

## 2. Underwater Enhancement + Super-Resolution

### Training

```bash
python scripts/enh_sr_train.py \
    --train-dir <train_data> \
    --val-dir <val_data> \
    --save-dir SR/checkpoints \
    --model-name UFO1202x_no_spatial_attention_tm
```

### Inference

```bash
python scripts/enh_sr_eval.py \
    --mode infer \
    --test-dir <test_data> \
    --test-save-dir SR/checkpoints \
    --model-name UFO1202x_no_spatial_attention_tm
```

---

# Convenience Launchers
## Linux

```bash
./run_tasks.sh enh_eval --mode infer
./run_tasks.sh enh_sr_eval --scale 4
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
| `--mode` | `eval` for evaluation, `infer` for inference |

---

# Available Models

| Model Name | Description |
|---|---|
| `Entire_LSUI` | Underwater image enhancement model |
| `UFO1202x_no_spatial_attention_tm` | Joint enhancement + SR model |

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

