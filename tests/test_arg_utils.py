import unittest

from utils.arg_utils import build_enh_eval_parser
from utils.arg_utils import build_enh_sr_eval_parser
from utils.arg_utils import build_enh_train_parser
from utils.arg_utils import parse_enh_eval_config
from utils.arg_utils import parse_enh_sr_eval_config
from utils.arg_utils import parse_enh_train_config


class TestArgUtils(unittest.TestCase):
    def test_parse_enh_train_config_builds_legacy_opt_shape(self):
        parser = build_enh_train_parser()
        opt = parse_enh_train_config(
            parser.parse_args(
                [
                    "--gpu", "0", "1",
                    "--model-name", "demo",
                    "--train-dir", "train_set",
                    "--val-dir", "val_set",
                    "--train-ps", "128", "160",
                    "--no-wandb",
                ]
            )
        )

        self.assertEqual(opt["GPU"], [0, 1])
        self.assertEqual(opt["TRAINING"]["MODEL_NAME"], "demo")
        self.assertEqual(opt["TRAINING"]["TRAIN_DIR"], "train_set")
        self.assertEqual(opt["TRAINING"]["VAL_DIR"], "val_set")
        self.assertEqual(opt["TRAINING"]["TRAIN_PS"], [128, 160])
        self.assertFalse(opt["TRAINING"]["WANDB"])

    def test_parse_enh_eval_config_returns_mode_and_test_shape(self):
        parser = build_enh_eval_parser()
        opt, mode = parse_enh_eval_config(
            parser.parse_args(
                [
                    "--mode", "infer",
                    "--test-dir", "sample_dir",
                    "--test-ps", "320", "320",
                    "--model-name", "eval_model",
                ]
            )
        )

        self.assertEqual(mode, "infer")
        self.assertEqual(opt["TEST"]["TEST_DIR"], "sample_dir")
        self.assertEqual(opt["TEST"]["TEST_PS"], [320, 320])
        self.assertEqual(opt["TRAINING"]["MODEL_NAME"], "eval_model")

    def test_parse_enh_sr_eval_config_keeps_scale(self):
        parser = build_enh_sr_eval_parser()
        opt, mode = parse_enh_sr_eval_config(
            parser.parse_args(
                [
                    "--test-dir", "sr_dir",
                    "--scale", "4",
                    "--mode", "eval",
                ]
            )
        )

        self.assertEqual(mode, "eval")
        self.assertEqual(opt["MODEL_DETAIL"]["SCALE"], 4)
        self.assertEqual(opt["TEST"]["TEST_DIR"], "sr_dir")


if __name__ == "__main__":
    unittest.main()
