import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF
from torchvision.utils import save_image
from tqdm import tqdm

from utils.device import training_device
from utils.dir_utils import get_last_path, mkdir
from utils.model_utils import load_model_state, network_parameters


def train(opt, super_resolution=False):
    from dataset import data_loader
    from loss.Charbonnier_Loss import L1_Charbonnier_loss as Charbonnier_Loss
    from loss.Gradient_Loss import Gradient_Loss
    from pytorch_msssim import MS_SSIM
    from tensorboardX import SummaryWriter
    from utils.image_utils import pad_img, torchPSNR, torchSSIM
    from warmup_scheduler import GradualWarmupScheduler

    if opt['TRAINING']['WANDB']:
        import wandb

    if super_resolution:
        from model.DAPT_SESR_SR_model import DAPT_SESR_SR as Model

        train_dataset = data_loader.get_training_SR_data
        val_dataset = data_loader.get_validation_SR_data
        dataset_options = {'scale': opt['MODEL_DETAIL']['SCALE']}
        optimizer_class = optim.AdamW
    else:
        from model.DAPT_SESR_model import DAPT_SESR as Model

        train_dataset = data_loader.get_training_data
        val_dataset = data_loader.get_validation_data
        dataset_options = {}
        optimizer_class = optim.Adam

    model_detail_opt = opt['MODEL_DETAIL']
    train_opt = opt['TRAINING']
    optim_opt = opt['OPTIM']

    device, device_ids = training_device(train_opt.get('DEVICE', 'auto'), opt['GPU'])

    torch.backends.cudnn.benchmark = device.type == "cuda"
    seed = 4
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model_name = train_opt['MODEL_NAME']
    model_dir = mkdir(os.path.join(train_opt['SAVE_DIR'], model_name, 'models'))
    result_dir = mkdir(os.path.join(train_opt['SAVE_DIR'], model_name, 'results'))
    log_dir = mkdir(os.path.join(train_opt['SAVE_DIR'], model_name, 'log'))
    train_data_dir = train_opt['TRAIN_DIR']
    val_data_dir = train_opt['VAL_DIR']

    print('================= Building Model =================')
    model = Model(model_detail_opt).to(device)
    if len(device_ids) > 1:
        model = nn.DataParallel(model, device_ids=device_ids)

    writer = SummaryWriter(log_dir=log_dir, filename_suffix=f'_{model_name}')

    new_lr = float(optim_opt['LR_INITIAL'])
    optimizer = optimizer_class(model.parameters(), lr=new_lr, betas=(0.9, 0.999), eps=1e-8)

    warmup_epochs = 3
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, optim_opt['EPOCHS'] - warmup_epochs),
                                                            eta_min=float(optim_opt['LR_MIN']))
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs,
                                       after_scheduler=scheduler_cosine)

    MS_SSIM_loss = MS_SSIM(win_size=11, win_sigma=1.5, data_range=1, size_average=True, channel=3).to(device)
    Gradient_loss = Gradient_Loss().to(device)
    Charbonnier_loss = Charbonnier_Loss().to(device)

    start_epoch, best_epoch_psnr, best_epoch_ssim, best_psnr, best_ssim = 1, 1, 1, 0., 0.
    if train_opt['RESUME']:
        print("================= Loading Resuming configuration ================= ")
        path_chk_rest = get_last_path(model_dir, '_latest.pth')
        checkpoint = torch.load(path_chk_rest, map_location="cpu", weights_only=True)
        load_model_state(model, checkpoint["state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_psnr, best_ssim = checkpoint["PSNR"], checkpoint["SSIM"]
        best_epoch_psnr = checkpoint.get("best_epoch_psnr", best_epoch_psnr)
        best_epoch_ssim = checkpoint.get("best_epoch_ssim", best_epoch_ssim)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
            scheduler_cosine.load_state_dict(checkpoint["scheduler_cosine"])
        else:
            for _ in range(1, start_epoch):
                scheduler.step()
        new_lr = scheduler.get_last_lr()[0]

    print("================= Creating dataloader ================= ")
    train_loader = DataLoader(dataset=train_dataset(train_data_dir, {'patch_size': train_opt['TRAIN_PS']}, **dataset_options),
                              batch_size=optim_opt['BATCH'], shuffle=True, num_workers=train_opt['NUM_WORKS'])
    val_loader = DataLoader(dataset=val_dataset(val_data_dir, {'patch_size': train_opt['VAL_PS']}, **dataset_options),
                            batch_size=1, shuffle=True, num_workers=train_opt['NUM_WORKS'])

    print(f'''================ Training details ================
    ------------------------------------------------------------------
        Model Name:   {model_name}
        Train patches size: {train_opt['TRAIN_PS']}
        Val patches size:   {train_opt['VAL_PS']}
        Model parameters:   {network_parameters(model)}
        Start/End epochs:   {str(start_epoch) + '~' + str(optim_opt['EPOCHS'])}
        Best PSNR:          {str(best_psnr)}
        Best SSIM:          {str(best_ssim)}
        Batch sizes:        {optim_opt['BATCH']}
        Learning rate:      {new_lr}
        Device:             {device} {device_ids}''')
    print('------------------------------------------------------------------')
    if train_opt["WANDB"]:
        wandb.init(
            project=train_opt['DATASET'] + '_' + train_opt["WANDB_PROJREC_NAME"],
            name=train_opt["MODEL_NAME"],
            notes='degraded underwater image in channel concat transmission ,and then swin transformer(head=1), TM provide the q and \
                  degraded underwater image provide the kv',
            resume=train_opt['RESUME'],

            config={
                "epochs": optim_opt['EPOCHS'],
                "dateset": train_opt['DATASET'],
                "inchannel": model_detail_opt['IN_CHANS'],
                "outchannel": model_detail_opt['OUT_CHANS'],
                "batchsize": optim_opt['BATCH'],
                "lr_max": optim_opt['LR_INITIAL'],
                "lr_min": optim_opt['LR_MIN'],
                "train_numworks": train_opt['NUM_WORKS']
            })

    def training_state(epoch):
        return {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': {key: value for key, value in scheduler.state_dict().items() if key != 'after_scheduler'},
            'scheduler_cosine': scheduler_cosine.state_dict(),
            'PSNR': best_psnr,
            'SSIM': best_ssim,
            'best_epoch_psnr': best_epoch_psnr,
            'best_epoch_ssim': best_epoch_ssim,
        }

    total_start_time = time.time()
    print('================ Training ================')
    for epoch in range(start_epoch, optim_opt['EPOCHS'] + 1):
        epoch_start_time = time.time()
        epoch_loss_total, epoch_loss_l1, epoch_loss_msssim, epoch_loss_gradient = 0, 0, 0, 0

        model.train()

        pbar = tqdm(train_loader)
        for inputs, target in pbar:
            optimizer.zero_grad()
            inputs, target = inputs.to(device), target.to(device)
            restored = model(inputs)

            loss_l1_charbonnier = Charbonnier_loss(restored, target)
            loss_msssim = 1 - MS_SSIM_loss(restored, target)
            loss_gradient = Gradient_loss(restored, target)
            loss_total = loss_l1_charbonnier + loss_msssim + 2 * loss_gradient

            with torch.no_grad():
                pbar.set_description(
                    f"[Epoch] {epoch} [TRAIN] [Loss] {loss_total.item():.4f} "
                    f"[PSNR] {torchPSNR(restored, target):.4f} "
                    f"[SSIM] {torchSSIM(restored, target):.4f}"
                )
            loss_total.backward()
            optimizer.step()
            if super_resolution:
                scheduler.step()

            epoch_loss_l1 += loss_l1_charbonnier.item()
            epoch_loss_gradient += loss_gradient.item()
            epoch_loss_msssim += loss_msssim.item()
            epoch_loss_total += loss_total.item()
        if train_opt["WANDB"]:
            losses = {
                "epoch_loss_total": epoch_loss_total,
                "epoch_loss_msssim": epoch_loss_msssim,
                "epoch_loss_gradient": epoch_loss_gradient,
                "epoch_loss_l1": epoch_loss_l1,
            }
            if super_resolution:
                losses = {f"{name}_SR": value for name, value in losses.items()}
                losses["epoch_loss_point_SR"] = 0
            wandb.log(losses)
        if epoch % train_opt['VAL_INTERVAL'] == 0:
            model.eval()
            PSNRs, SSIMs = [], []
            pbar = tqdm(val_loader)
            with torch.no_grad():
                for inputs, target, *_ in pbar:
                    inputs, target = inputs.to(device), target.to(device)
                    restored = model(inputs)
                    psnr = torchPSNR(restored, target)
                    ssim = torchSSIM(restored, target)
                    PSNRs.append(psnr)
                    SSIMs.append(ssim)
                    pbar.set_description(f"[Epoch] {epoch} [VALID] [PSNR] {psnr:.4f} [SSIM] {ssim:.4f}")

            PSNRs = torch.stack(PSNRs).mean().item()
            SSIMs = torch.stack(SSIMs).mean().item()

            prepare_preview = pad_img if super_resolution else TF.resize
            preview = prepare_preview(inputs[0, :3], train_opt['VAL_PS'])
            save_image(torch.cat((preview, restored[0], target[0]), dim=-1),
                       os.path.join(result_dir, f"{epoch}.png"))

            if PSNRs > best_psnr:
                best_psnr = PSNRs
                best_epoch_psnr = epoch
                torch.save({'epoch': epoch,
                            'state_dict': model.state_dict(),
                            'PSNR': best_psnr,
                            'SSIM': best_ssim
                            }, os.path.join(model_dir, "model_bestPSNR.pth"))
            print("[PSNR] {:.4f} [Best_PSNR] {:.4f} (epoch {})".format(PSNRs, best_psnr, best_epoch_psnr))

            if SSIMs > best_ssim:
                best_ssim = SSIMs
                best_epoch_ssim = epoch
                torch.save({'epoch': epoch,
                            'state_dict': model.state_dict(),
                            'PSNR': best_psnr,
                            'SSIM': best_ssim
                            }, os.path.join(model_dir, "model_bestSSIM.pth"))
            print("[SSIM] {:.4f}  [Best_SSIM] {:.4f} (epoch {})".format(SSIMs, best_ssim, best_epoch_ssim))

            if train_opt["WANDB"]:
                wandb.log({"PSNR": PSNRs, "SSIM": SSIMs})

            if not super_resolution:
                torch.save(training_state(epoch), os.path.join(model_dir, f"model_epoch{epoch}.pth"))

            writer.add_scalar('val/PSNR', PSNRs, epoch)
            writer.add_scalar('val/SSIM', SSIMs, epoch)
        if not super_resolution:
            scheduler.step()

        print("------------------------------------------------------------------")
        print(
            "[Epoch] {} [Time] {:.4f} [Loss] {:.4f} [Loss_C] {:.4f} [loss_m] {:.4f} [loss_g] {:.4f}  [Learning Rate] {:.6f}".format(
                epoch,
                time.time() - epoch_start_time,
                epoch_loss_total,
                epoch_loss_l1,
                epoch_loss_msssim,
                epoch_loss_gradient,
                scheduler.get_last_lr()[0]))
        print("------------------------------------------------------------------")

        torch.save(training_state(epoch), os.path.join(model_dir, "model_latest.pth"))

        writer.add_scalar('train/loss', epoch_loss_total, epoch)
        writer.add_scalar('train/lr', scheduler.get_last_lr()[0], epoch)
    writer.close()

    print('Total training time: {:.1f} hours'.format(((time.time() - total_start_time) / 60 / 60)))
    if train_opt["WANDB"]:
        wandb.finish()
