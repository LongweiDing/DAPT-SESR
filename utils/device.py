import os

import torch


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device auto, mps, or cpu.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {device.index} is outside the visible device range.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use --device auto or cpu.")
    return device


def training_device(requested, gpu_ids):
    if requested == "auto" or requested.startswith("cuda"):
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))

    device = resolve_device(requested)
    if device.type != "cuda" or (requested != "auto" and device.index is not None):
        return device, []

    return torch.device("cuda:0"), list(range(torch.cuda.device_count()))
