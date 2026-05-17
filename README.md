# Dual attention and cross physical-guided Transformers for simultaneous enhancement and super-resolution of underwater imagery

This project now uses command line arguments instead of YAML runtime configs.

Examples:

```bash
python scripts/enh_train.py --train-dir <train_data> --val-dir <val_data> --save-dir UIE/checkpoints --model-name Entire_LSUI
python scripts/enh_eval.py --mode eval --test-dir <test_data> --test-save-dir UIE/checkpoints --model-name Entire_LSUI
python scripts/enh_sr_train.py --train-dir <train_data> --val-dir <val_data> --save-dir SR/checkpoints --model-name UFO1202x_no_spatial_attention_tm
python scripts/enh_sr_eval.py --mode infer --test-dir <test_data> --test-save-dir SR/checkpoints --model-name UFO1202x_no_spatial_attention_tm
```

Convenience launchers:

```bash
run_tasks.bat enh_train
run_tasks.bat enh_sr_train --epochs 200 --batch 8
./run_tasks.sh enh_eval --mode infer
./run_tasks.sh enh_sr_eval --scale 4
```

Before first use, edit the default dataset paths near the top of `run_tasks.bat` or `run_tasks.sh`.
