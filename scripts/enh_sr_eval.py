import torchvision
import os
from utils.dir_utils import mkdir, get_last_path
from utils.model_utils import load_checkpoint
from tqdm import tqdm
import torchvision.transforms.functional as TF
from utils.arg_utils import build_enh_sr_eval_parser, parse_enh_sr_eval_config


def get_dataloader(opt_test, mode, scale):
    from dataset import get_infer_SR_data, get_test_SR_data
    from torch.utils.data import DataLoader

    if mode == 'eval':
        loader = DataLoader(dataset=get_test_SR_data(opt_test['TEST_DIR'], {'patch_size': opt_test['TEST_PS']}, scale=scale),
                            batch_size=1, shuffle=False, num_workers=opt_test['NUM_WORKS'])
    elif mode == 'infer':
        loader = DataLoader(dataset=get_infer_SR_data(opt_test['TEST_DIR'], {'patch_size': opt_test['TEST_PS']}, scale=scale),
                            batch_size=1, shuffle=False, num_workers=opt_test['NUM_WORKS'])
    return loader

def main(test_loader, opt_test, mode, model, device, result_dir):
    import torch
    from utils.image_utils import torchPSNR, torchSSIM

    if mode == 'eval':
        PSNRs, SSIMs = [], []
        for i, data in enumerate(tqdm(test_loader)):
            input = data[0].to(device)
            target_SR = data[1].to(device)
            with torch.no_grad():
                restored_SR = model(input)
            PSNRs.append(torchPSNR(restored_SR, target_SR))
            SSIMs.append(torchSSIM(restored_SR, target_SR))
            torchvision.utils.save_image(torch.cat((TF.resize(input[0,0:3,:,:], opt_test['TEST_PS']),
                                                    restored_SR[0], target_SR[0]), -1),
                                         os.path.join(result_dir, str(i) + '.png'))
        print(
            "[PSNR] mean: {:.4f} std: {:.4f}".format(torch.stack(PSNRs).mean().item(), torch.stack(PSNRs).std().item()))
        print(
            "[SSIM] mean: {:.4f} std: {:.4f}".format(torch.stack(SSIMs).mean().item(), torch.stack(SSIMs).std().item()))
    elif mode == 'infer':
        for i, data in enumerate(tqdm(test_loader)):
            input = data.to(device)
            with torch.no_grad():
                restored_SR = model(input)
            torchvision.utils.save_image(torch.cat((TF.resize(input[0], opt_test['TEST_PS']),
                                                    restored_SR[0]), -1),
                                         os.path.join(result_dir, str(i) + '.png'))


if __name__ == '__main__':
    parser = build_enh_sr_eval_parser()
    opt, mode = parse_enh_sr_eval_config(parser.parse_args())
    opt_test = opt['TEST']
    device = opt_test['DEVICE']
    model_detail_opt = opt['MODEL_DETAIL']
    result_dir = os.path.join(opt_test['SAVE_DIR'], opt['TRAINING']['MODEL_NAME'], 'test_results')
    mkdir(result_dir)

    from model.DAPT_SESR_SR_model import DAPT_SESR_SR

    model = DAPT_SESR_SR(model_detail_opt).to(device)
    path_chk_rest = get_last_path(os.path.join(opt_test['SAVE_DIR'], opt['TRAINING']['MODEL_NAME'], 'models'),
                                  '_bestSSIM.pth')
    load_checkpoint(model, path_chk_rest)
    model.eval()

    test_loader = get_dataloader(opt_test, mode, model_detail_opt['SCALE'])
    main(test_loader, opt_test, mode, model, device, result_dir)
