import os
from glob import glob

try:
    from natsort import natsorted
except ImportError:
    def natsorted(items):
        return sorted(items)


def mkdirs(paths):
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)

def mkdir(path):
    os.makedirs(path, exist_ok=True)
    return path


def get_last_path(path, session):
    matches = natsorted(glob(os.path.join(path, f"*{session}")))
    if not matches:
        raise FileNotFoundError(f"No checkpoint ending in {session!r} found in {path}")
    return matches[-1]
