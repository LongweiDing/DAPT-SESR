import torch
from torch import nn
from einops import rearrange
import torch.utils.checkpoint as checkpoint
from networks.Swin_trans_fuse import SwinTransformerBlock
from networks.basic_block import DualTransformerBlock


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor, H, W) -> torch.Tensor:
        B, N, C = x.shape
        tx = x.transpose(1, 2).view(B, C, H, W)
        conv_x = self.dwconv(tx)
        return conv_x.flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.fc1 = nn.Linear(c1, c2)
        self.dwconv = DWConv(c2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(c2, c1)
        self.norm1 = nn.LayerNorm(c2)
        self.norm2 = nn.LayerNorm(c2)
        self.norm3 = nn.LayerNorm(c2)

    def forward(self, x: torch.Tensor, H, W) -> torch.Tensor:
        ax = self.act(self.norm1(self.dwconv(self.fc1(x), H, W) + self.fc1(x)))
        out = self.fc2(ax)
        return out


class Add_fuse(nn.Module):
    def __init__(self, dim, if_trans):
        super(Add_fuse, self).__init__()
        self.trans_first = DualTransformerBlock(dim, 320, 512, 1, token_mlp="mix")
        self.a = torch.nn.Parameter(torch.ones(1), requires_grad=True)
        self.if_trans = if_trans

    def forward(self, input, tm):
        fu = (1 - self.a) * input + tm * self.a
        if self.if_trans:
            B, C, H, W = fu.shape
            fu = rearrange(fu, 'B C H W->B (H W) C', B=B, H=H, W=W, C=C)
            fu = self.trans_first(fu)
            fu = rearrange(fu, 'B (H W) C->B C H W', B=B, H=H, W=W, C=C)
        return fu


class Mul_fuse(nn.Module):
    def __init__(self, dim):
        super(Mul_fuse, self).__init__()
        self.trans_first = DualTransformerBlock(dim, 320, 512, token_mlp="mix")

    def forward(self, input, tm):
        fu = input @ tm
        B, C, H, W = fu.shape
        # fu = rearrange(fu, 'B C H W->B (H W) C', B=B, H=H, W=W, C=C)
        # fu = self.trans_first(fu)
        # fu = rearrange(fu, 'B (H W) C->B C H W', B=B, H=H, W=W, C=C)
        return fu


class Concat_fuse(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, if_trans=False, use_checkpoint=False):
        super(Concat_fuse, self).__init__()
        self.trans_first = nn.ModuleList(SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                                              num_heads=num_heads, window_size=window_size,
                                                              shift_size=window_size // 2,
                                                              mlp_ratio=mlp_ratio,
                                                              qkv_bias=qkv_bias, qk_scale=qk_scale,
                                                              drop=drop, attn_drop=attn_drop,
                                                              drop_path=drop_path,
                                                              norm_layer=norm_layer) for i in range(2))
        self.if_trans = if_trans
        self.use_checkpoint = use_checkpoint

    def forward(self, inpur, tm):
        fu = torch.cat([inpur, tm], dim=1)
        if self.if_trans:
            B, C, H, W = fu.shape
            fu = rearrange(fu, 'B C H W->B (H W) C', B=B, H=H, W=W, C=C)
            for blk in self.trans_first:
                if self.use_checkpoint:
                    fu = checkpoint.checkpoint(blk, fu)
                else:
                    fu = blk(fu)

            fu = rearrange(fu, 'B (H W) C->B C H W', B=B, H=H, W=W, C=C)
        return fu

#
# a = torch.rand(2, 3, 256, 256)
# b = torch.rand(2, 1, 256, 256)
# net = Mul_fuse(3)
# b = net(a, b)
# print(b.shape)
# # from PIL import Image
# # import torch
# import numpy as np
# import torchvision.transforms.functional as TF
#
# img1 = Image.open('/home/adi/Ding_project/Data/UIEB90_TM/train_data/input_TM/3_img__TM.png').convert('RGB')
# img2 = Image.open('/home/adi/Ding_project/Data/UIEB90_TM/train_data/target/3_img_.png').convert('RGB')
#
# tensor_img1 = torch.tensor(np.array(img1)).permute(2, 0, 1)
# tensor_img2 = torch.tensor(np.array(img2)).permute(2, 0, 1)
# tensor_img3 = torch.zeros(3, 256, 256).to(torch.float)
# x11 = TF.resize(tensor_img1, [256, 256])
# x22 = TF.resize(tensor_img2, [256, 256])
# feature_fusion = Fusion(256, 3, 3, 3, head_count=1, token_mlp_mode="mix_skip")
# x1 = torch.unsqueeze(x11, 0).to(torch.float)
# x2 = torch.unsqueeze(x22, 0).to(torch.float)
# b, c, h, w = x1.shape
# x1_ = rearrange(x1, "b c h w->b (h w) c")
# x2_ = rearrange(x2, "b c h w->b (h w) c")
# output = feature_fusion(x1_, x2_)
#
# # TF.to_pil_image(x11).show()
#
# print(output.shape)
