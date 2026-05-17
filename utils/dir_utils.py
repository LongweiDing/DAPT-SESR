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
    if not os.path.exists(path):
        os.makedirs(path)
    return path


def get_last_path(path, session):
    return natsorted(glob(os.path.join(path, '*%s' % session)))[-1]
