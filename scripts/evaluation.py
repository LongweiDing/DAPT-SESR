import os

import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import resize, to_pil_image
from torchvision.utils import save_image
from tqdm import tqdm

from utils.device import resolve_device
from utils.dir_utils import get_last_path, mkdir
from utils.model_utils import load_checkpoint


def evaluate(opt, mode, super_resolution=False):
    test_opt = opt["TEST"]
    model_opt = opt["MODEL_DETAIL"]
    model_dir = os.path.join(test_opt["SAVE_DIR"], opt["TRAINING"]["MODEL_NAME"])
    patch_size = test_opt["TEST_PS"]
    device = resolve_device(test_opt["DEVICE"])

    if super_resolution:
        from model.DAPT_SESR_SR_model import DAPT_SESR_SR as Model

        checkpoint_suffix = "_bestSSIM.pth"
        result_name = "test_results"
    else:
        from model.DAPT_SESR_model import DAPT_SESR as Model

        checkpoint_suffix = "_latest.pth"
        result_name = "C60_test_results"

    checkpoint_path = get_last_path(os.path.join(model_dir, "models"), checkpoint_suffix)
    model = Model(model_opt)
    load_checkpoint(model, checkpoint_path)
    model.to(device).eval()

    scale = model_opt["SCALE"] if super_resolution else None
    loader = get_dataloader(test_opt, mode, scale)
    result_dir = mkdir(os.path.join(model_dir, result_name))
    evaluate_batches(loader, model, device, result_dir, mode, patch_size, super_resolution)


def get_dataloader(test_opt, mode, scale=None):
    from dataset import data_loader

    if scale is None:
        dataset_factory = data_loader.get_test_data if mode == "eval" else data_loader.get_infer_data
        dataset_options = {}
    else:
        dataset_factory = data_loader.get_test_SR_data if mode == "eval" else data_loader.get_infer_SR_data
        dataset_options = {"scale": scale}
    dataset = dataset_factory(test_opt["TEST_DIR"], {"patch_size": test_opt["TEST_PS"]}, **dataset_options)
    if not len(dataset):
        raise ValueError(f"No evaluation images found in {test_opt['TEST_DIR']}")
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=test_opt["NUM_WORKS"])


@torch.no_grad()
def evaluate_batches(loader, model, device, result_dir, mode, patch_size, super_resolution):
    if mode == "eval":
        from utils.image_utils import torchPSNR, torchSSIM

        scores = {"PSNR": [], "SSIM": []}
    elif mode == "metric":
        import numpy as np

        from metrics.uciqe import getUCIQE
        from metrics.uqim import getUIQM

        scores = {"UCIQE": [], "UIQM": []}
    else:
        scores = {}

    for index, batch in enumerate(tqdm(loader)):
        if mode == "eval":
            inputs, target = batch[:2]
            target = target.to(device)
        else:
            inputs = batch

        inputs = inputs.to(device)
        restored = model(inputs)
        preview = restored[0]
        if mode == "eval":
            scores["PSNR"].append(torchPSNR(restored, target).item())
            scores["SSIM"].append(torchSSIM(restored, target).item())
            if super_resolution:
                preview = torch.cat((resize(inputs[0, :3], patch_size), preview, target[0]), dim=-1)
        else:
            if mode == "metric":
                image = np.asarray(to_pil_image(preview.detach().cpu().clamp(0, 1)))
                scores["UCIQE"].append(getUCIQE(image))
                scores["UIQM"].append(getUIQM(image))
            preview = torch.cat((resize(inputs[0, :3], patch_size), preview), dim=-1)
        save_image(preview, os.path.join(result_dir, f"{index}.png"))

    for name, values in scores.items():
        samples = torch.tensor(values, dtype=torch.float64)
        print(f"[{name}] mean: {samples.mean():.4f} std: {samples.std():.4f}")
