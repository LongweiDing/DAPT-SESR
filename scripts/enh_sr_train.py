if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.arg_utils import build_enh_sr_train_parser, parse_enh_sr_train_config


def main(opt):
    from scripts.training import train

    train(opt, super_resolution=True)


if __name__ == "__main__":
    parser = build_enh_sr_train_parser()
    main(parse_enh_sr_train_config(parser.parse_args()))
