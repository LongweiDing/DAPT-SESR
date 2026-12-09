if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.arg_utils import build_enh_eval_parser, parse_enh_eval_config


def get_dataloader(opt_test, mode):
    from scripts.evaluation import get_dataloader as load_batches

    return load_batches(opt_test, mode)


def main(test_loader, opt_test, mode, model, device, result_dir):
    from scripts.evaluation import evaluate_batches

    evaluate_batches(test_loader, model, device, result_dir, mode, opt_test["TEST_PS"], super_resolution=False)


def cli():
    parser = build_enh_eval_parser()
    opt, mode = parse_enh_eval_config(parser.parse_args())

    from scripts.evaluation import evaluate

    evaluate(opt, mode, super_resolution=False)


if __name__ == "__main__":
    cli()
