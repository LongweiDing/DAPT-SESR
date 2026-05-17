from utils.arg_utils import build_enh_eval_parser
from utils.arg_utils import build_enh_sr_eval_parser
from utils.arg_utils import build_enh_sr_train_parser
from utils.arg_utils import build_enh_train_parser


PARSER_BUILDERS = {
    "enh_train": build_enh_train_parser,
    "enh_eval": build_enh_eval_parser,
    "enh_sr_train": build_enh_sr_train_parser,
    "enh_sr_eval": build_enh_sr_eval_parser,
}


def get_parser(task="enh_sr_train"):
    if task not in PARSER_BUILDERS:
        raise ValueError(f"Unknown task '{task}'. Available tasks: {sorted(PARSER_BUILDERS)}")
    return PARSER_BUILDERS[task]()
