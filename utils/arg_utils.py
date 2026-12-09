import argparse
from copy import deepcopy


ENH_DEFAULTS = {
    "GPU": [0, 1],
    "MODEL_DETAIL": {
        "IN_CHANS": 4,
        "OUT_CHANS": 3,
        "IMG_SIZE": [256, 256],
        "PATCH_SIZE": 2,
        "WIN_SIZE": 8,
        "SIZE": 16,
        "EMB_DIM": 32,
        "DEPTH_EN": [2, 2, 2, 2],
        "HEAD_NUM": [8, 8, 8, 8],
        "MLP_RATIO": 4.0,
        "QKV_BIAS": True,
        "QK_SCALE": 8,
        "DROP_RATE": 0.0,
        "ATTN_DROP_RATE": 0.0,
        "DROP_PATH_RATE": 0.1,
        "APE": False,
        "PATCH_NORM": True,
        "USE_CHECKPOINTS": False,
        "FUSE_STYLE": "cat",
    },
    "OPTIM": {
        "BATCH": 16,
        "EPOCHS": 400,
        "LR_INITIAL": 1e-3,
        "LR_MIN": 1e-6,
        "BETA1": 0.9,
    },
    "TRAINING": {
        "MODEL_NAME": "Entire_LSUI",
        "DATASET": "LSUI",
        "WANDB": True,
        "WANDB_PROJREC_NAME": "Image_Enhancement",
        "VAL_INTERVAL": 400,
        "RANDOM_SPLIT": False,
        "NUM_WORKS": 16,
        "TEST_NUM": 300,
        "RESUME": True,
        "TRAIN_PS": [256, 256],
        "VAL_PS": [256, 256],
        "TRAIN_DIR": "/home/adi/Ding_project/Data/LSUI_TM/train_data",
        "VAL_DIR": "/home/adi/Ding_project/Data/LSUI_TM/test_data",
        "SAVE_DIR": "UIE/checkpoints",
    },
    "TEST": {
        "DEVICE": "auto",
        "NUM_WORKS": 16,
        "SAVE_DIR": "UIE/checkpoints",
        "TEST_PS": [256, 256],
        "TEST_DIR": "/home/adi/Ding_project/Data/UIEB90_TM/C60",
    },
}


ENH_SR_DEFAULTS = {
    "GPU": [0, 1],
    "MODEL_DETAIL": {
        "IN_CHANS": 3,
        "OUT_CHANS": 3,
        "HR_SIZE": [256, 256],
        "SCALE": 2,
        "PATCH_SIZE": 2,
        "WIN_SIZE": 8,
        "EMB_DIM": 32,
        "DEPTH_EN": [2, 2, 2, 2],
        "HEAD_NUM": [8, 8, 8, 8],
        "MLP_RATIO": 4.0,
        "QKV_BIAS": True,
        "QK_SCALE": 8,
        "DROP_RATE": 0.0,
        "ATTN_DROP_RATE": 0.0,
        "DROP_PATH_RATE": 0.1,
        "APE": False,
        "PATCH_NORM": True,
        "USE_CHECKPOINTS": False,
        "FUSE_STYLE": "cat",
    },
    "OPTIM": {
        "BATCH": 16,
        "EPOCHS": 8000,
        "LR_INITIAL": 1e-3,
        "LR_MIN": 1e-6,
        "BETA1": 0.9,
    },
    "TRAINING": {
        "MODEL_NAME": "UFO1202x_no_spatial_attention_tm",
        "DATASET": "UFO120",
        "WANDB": False,
        "WANDB_PROJREC_NAME": "Image_Super-Resolution",
        "VAL_INTERVAL": 10,
        "RANDOM_SPLIT": False,
        "NUM_WORKS": 0,
        "TEST_NUM": 300,
        "RESUME": True,
        "TRAIN_PS": [256, 256],
        "VAL_PS": [256, 256],
        "TRAIN_DIR": "/home/adi/Ding_project/Data/UFO120_TM/train_data",
        "VAL_DIR": "/home/adi/Ding_project/Data/UFO120_TM//test_data",
        "SAVE_DIR": "SR/checkpoints",
    },
    "TEST": {
        "DEVICE": "auto",
        "NUM_WORKS": 16,
        "SAVE_DIR": "SR/checkpoints",
        "TEST_PS": [256, 256],
        "TEST_DIR": "/home/adi/Ding_project/Data/UFO120_TM//test_data",
    },
}


def _copy_defaults(defaults):
    return deepcopy(defaults)


def _build_base_parser(description):
    return argparse.ArgumentParser(description=description)


def _add_common_model_args(parser, defaults, size_key):
    model_defaults = defaults["MODEL_DETAIL"]
    size_dest = size_key.lower()
    parser.add_argument("--gpu", nargs="+", type=int, default=defaults["GPU"])
    parser.add_argument("--in-chans", type=int, default=model_defaults["IN_CHANS"])
    parser.add_argument("--out-chans", type=int, default=model_defaults["OUT_CHANS"])
    parser.add_argument(
        f"--{size_key.replace('_', '-').lower()}",
        dest=size_dest,
        nargs=2,
        type=int,
        default=model_defaults[size_key],
    )
    parser.add_argument("--patch-size", type=int, default=model_defaults["PATCH_SIZE"])
    parser.add_argument("--win-size", type=int, default=model_defaults["WIN_SIZE"])
    parser.add_argument("--emb-dim", type=int, default=model_defaults["EMB_DIM"])
    parser.add_argument("--depth-en", nargs=4, type=int, default=model_defaults["DEPTH_EN"])
    parser.add_argument("--head-num", nargs=4, type=int, default=model_defaults["HEAD_NUM"])
    parser.add_argument("--mlp-ratio", type=float, default=model_defaults["MLP_RATIO"])
    parser.add_argument("--qk-scale", type=int, default=model_defaults["QK_SCALE"])
    parser.add_argument("--drop-rate", type=float, default=model_defaults["DROP_RATE"])
    parser.add_argument("--attn-drop-rate", type=float, default=model_defaults["ATTN_DROP_RATE"])
    parser.add_argument("--drop-path-rate", type=float, default=model_defaults["DROP_PATH_RATE"])
    parser.add_argument("--fuse-style", type=str, default=model_defaults["FUSE_STYLE"])
    parser.add_argument("--qkv-bias", action=argparse.BooleanOptionalAction, default=model_defaults["QKV_BIAS"])
    parser.add_argument("--ape", action=argparse.BooleanOptionalAction, default=model_defaults["APE"])
    parser.add_argument("--patch-norm", action=argparse.BooleanOptionalAction, default=model_defaults["PATCH_NORM"])
    parser.add_argument(
        "--use-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=model_defaults["USE_CHECKPOINTS"],
    )


def _add_enh_model_args(parser, defaults):
    _add_common_model_args(parser, defaults, "IMG_SIZE")
    parser.add_argument("--size", type=int, default=defaults["MODEL_DETAIL"]["SIZE"])


def _add_enh_sr_model_args(parser, defaults):
    _add_common_model_args(parser, defaults, "HR_SIZE")
    parser.add_argument("--scale", type=int, default=defaults["MODEL_DETAIL"]["SCALE"])


def _add_train_args(parser, defaults):
    train_defaults = defaults["TRAINING"]
    optim_defaults = defaults["OPTIM"]
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--batch", type=int, default=optim_defaults["BATCH"])
    parser.add_argument("--epochs", type=int, default=optim_defaults["EPOCHS"])
    parser.add_argument("--lr-initial", type=float, default=optim_defaults["LR_INITIAL"])
    parser.add_argument("--lr-min", type=float, default=optim_defaults["LR_MIN"])
    parser.add_argument("--beta1", type=float, default=optim_defaults["BETA1"])
    parser.add_argument("--model-name", type=str, default=train_defaults["MODEL_NAME"])
    parser.add_argument("--dataset", type=str, default=train_defaults["DATASET"])
    parser.add_argument("--wandb-projrec-name", type=str, default=train_defaults["WANDB_PROJREC_NAME"])
    parser.add_argument("--val-interval", type=int, default=train_defaults["VAL_INTERVAL"])
    parser.add_argument("--num-works", type=int, default=train_defaults["NUM_WORKS"])
    parser.add_argument("--test-num", type=int, default=train_defaults["TEST_NUM"])
    parser.add_argument("--train-ps", nargs=2, type=int, default=train_defaults["TRAIN_PS"])
    parser.add_argument("--val-ps", nargs=2, type=int, default=train_defaults["VAL_PS"])
    parser.add_argument("--train-dir", type=str, default=train_defaults["TRAIN_DIR"])
    parser.add_argument("--val-dir", type=str, default=train_defaults["VAL_DIR"])
    parser.add_argument("--save-dir", type=str, default=train_defaults["SAVE_DIR"])
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=train_defaults["WANDB"])
    parser.add_argument(
        "--random-split",
        action=argparse.BooleanOptionalAction,
        default=train_defaults["RANDOM_SPLIT"],
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=train_defaults["RESUME"])


def _add_test_args(parser, defaults):
    test_defaults = defaults["TEST"]
    train_defaults = defaults["TRAINING"]
    parser.add_argument("--mode", type=str, default="eval", choices=["infer", "eval", "metric"])
    parser.add_argument("--device", type=str, default=test_defaults["DEVICE"])
    parser.add_argument("--test-num-works", type=int, default=test_defaults["NUM_WORKS"])
    parser.add_argument("--test-save-dir", type=str, default=test_defaults["SAVE_DIR"])
    parser.add_argument("--test-ps", nargs=2, type=int, default=test_defaults["TEST_PS"])
    parser.add_argument("--test-dir", type=str, default=test_defaults["TEST_DIR"])
    parser.add_argument("--model-name", type=str, default=train_defaults["MODEL_NAME"])


def _namespace_to_common_opt(args, defaults, size_key):
    opt = _copy_defaults(defaults)
    size_dest = size_key.lower()
    model_detail = opt["MODEL_DETAIL"]
    train_opt = opt["TRAINING"]
    optim_opt = opt["OPTIM"]
    test_opt = opt["TEST"]

    opt["GPU"] = list(args.gpu)
    model_detail["IN_CHANS"] = args.in_chans
    model_detail["OUT_CHANS"] = args.out_chans
    model_detail[size_key] = list(getattr(args, size_dest))
    model_detail["PATCH_SIZE"] = args.patch_size
    model_detail["WIN_SIZE"] = args.win_size
    model_detail["EMB_DIM"] = args.emb_dim
    model_detail["DEPTH_EN"] = list(args.depth_en)
    model_detail["HEAD_NUM"] = list(args.head_num)
    model_detail["MLP_RATIO"] = args.mlp_ratio
    model_detail["QKV_BIAS"] = args.qkv_bias
    model_detail["QK_SCALE"] = args.qk_scale
    model_detail["DROP_RATE"] = args.drop_rate
    model_detail["ATTN_DROP_RATE"] = args.attn_drop_rate
    model_detail["DROP_PATH_RATE"] = args.drop_path_rate
    model_detail["APE"] = args.ape
    model_detail["PATCH_NORM"] = args.patch_norm
    model_detail["USE_CHECKPOINTS"] = args.use_checkpoints
    model_detail["FUSE_STYLE"] = args.fuse_style

    if hasattr(args, "batch"):
        train_opt["DEVICE"] = args.device
        optim_opt["BATCH"] = args.batch
        optim_opt["EPOCHS"] = args.epochs
        optim_opt["LR_INITIAL"] = args.lr_initial
        optim_opt["LR_MIN"] = args.lr_min
        optim_opt["BETA1"] = args.beta1
        train_opt["MODEL_NAME"] = args.model_name
        train_opt["DATASET"] = args.dataset
        train_opt["WANDB"] = args.wandb
        train_opt["WANDB_PROJREC_NAME"] = args.wandb_projrec_name
        train_opt["VAL_INTERVAL"] = args.val_interval
        train_opt["RANDOM_SPLIT"] = args.random_split
        train_opt["NUM_WORKS"] = args.num_works
        train_opt["TEST_NUM"] = args.test_num
        train_opt["RESUME"] = args.resume
        train_opt["TRAIN_PS"] = list(args.train_ps)
        train_opt["VAL_PS"] = list(args.val_ps)
        train_opt["TRAIN_DIR"] = args.train_dir
        train_opt["VAL_DIR"] = args.val_dir
        train_opt["SAVE_DIR"] = args.save_dir

    if hasattr(args, "test_dir"):
        test_opt["DEVICE"] = args.device
        test_opt["NUM_WORKS"] = args.test_num_works
        test_opt["SAVE_DIR"] = args.test_save_dir
        test_opt["TEST_PS"] = list(args.test_ps)
        test_opt["TEST_DIR"] = args.test_dir
        train_opt["MODEL_NAME"] = args.model_name

    return opt


def build_enh_train_parser():
    defaults = ENH_DEFAULTS
    parser = _build_base_parser("Train the enhancement model with command line arguments.")
    _add_enh_model_args(parser, defaults)
    _add_train_args(parser, defaults)
    return parser


def parse_enh_train_config(args):
    opt = _namespace_to_common_opt(args, ENH_DEFAULTS, "IMG_SIZE")
    opt["MODEL_DETAIL"]["SIZE"] = args.size
    return opt


def build_enh_eval_parser():
    defaults = ENH_DEFAULTS
    parser = _build_base_parser("Evaluate or infer with the enhancement model.")
    _add_enh_model_args(parser, defaults)
    _add_test_args(parser, defaults)
    return parser


def parse_enh_eval_config(args):
    opt = _namespace_to_common_opt(args, ENH_DEFAULTS, "IMG_SIZE")
    opt["MODEL_DETAIL"]["SIZE"] = args.size
    return opt, args.mode


def build_enh_sr_train_parser():
    defaults = ENH_SR_DEFAULTS
    parser = _build_base_parser("Train the enhancement+SR model with command line arguments.")
    _add_enh_sr_model_args(parser, defaults)
    _add_train_args(parser, defaults)
    return parser


def parse_enh_sr_train_config(args):
    opt = _namespace_to_common_opt(args, ENH_SR_DEFAULTS, "HR_SIZE")
    opt["MODEL_DETAIL"]["SCALE"] = args.scale
    return opt


def build_enh_sr_eval_parser():
    defaults = ENH_SR_DEFAULTS
    parser = _build_base_parser("Evaluate or infer with the enhancement+SR model.")
    _add_enh_sr_model_args(parser, defaults)
    _add_test_args(parser, defaults)
    return parser


def parse_enh_sr_eval_config(args):
    opt = _namespace_to_common_opt(args, ENH_SR_DEFAULTS, "HR_SIZE")
    opt["MODEL_DETAIL"]["SCALE"] = args.scale
    return opt, args.mode
