import torch
import os
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


def freeze(model):
    for p in model.parameters():
        p.requires_grad = False


def unfreeze(model):
    for p in model.parameters():
        p.requires_grad = True


def is_frozen(model):
    x = [p.requires_grad for p in model.parameters()]
    return not all(x)


def save_checkpoint(model_dir, state, session):
    epoch = state['epoch']
    model_out_path = os.path.join(model_dir, "model_epoch_{}_{}.pth".format(epoch, session))
    torch.save(state, model_out_path)


def load_model_state(model, state_dict, strict=True):
    if isinstance(model, torch.nn.DataParallel):
        model = model.module
    if state_dict and all(key.startswith("module.") for key in state_dict):
        consume_prefix_in_state_dict_if_present(state_dict, "module.")
    model.load_state_dict(state_dict, strict=strict)


def load_checkpoint(model, weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    load_model_state(model, checkpoint["state_dict"])


def load_checkpoint_multigpu(model, weights):
    load_checkpoint(model, weights)


def load_start_epoch(weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    epoch = checkpoint["epoch"]
    return epoch

def load_best_metrics(weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    return checkpoint["PSNR"], checkpoint["SSIM"]

def load_optim(optimizer, weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

def network_parameters(nets):
    num_params = sum(param.numel() for param in nets.parameters())
    return num_params
