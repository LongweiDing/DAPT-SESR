import math

import torch
import torch.nn as nn

import torch.utils.checkpoint as checkpoint
from einops import rearrange
from timm.models.layers import to_2tuple, trunc_normal_
from networks.basic_block import DualTransformerBlock
from networks.fusion_tm_input import Add_fuse, Mul_fuse, Concat_fuse


class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x


# Dual up-sample
class UpSample(nn.Module):
    def __init__(self, input_resolution, in_channels, scale_factor):
        super(UpSample, self).__init__()
        self.input_resolution = input_resolution
        self.factor = scale_factor

        if self.factor == 2:
            self.conv = nn.Conv2d(in_channels, in_channels // 2, 1, 1, 0, bias=False)
            self.up_p = nn.Sequential(nn.Conv2d(in_channels, 2 * in_channels, 1, 1, 0, bias=False),
                                      nn.PReLU(),
                                      nn.PixelShuffle(scale_factor),
                                      nn.Conv2d(in_channels // 2, in_channels // 2, 1, stride=1, padding=0, bias=False))

            self.up_b = nn.Sequential(nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                                      nn.PReLU(),
                                      nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
                                      nn.Conv2d(in_channels, in_channels // 2, 1, stride=1, padding=0, bias=False))
        elif self.factor == 0:  # enhance
            self.conv = nn.Conv2d(2 * in_channels, in_channels, 1, 1, 0, bias=False)
            self.up_p = nn.Sequential(nn.Conv2d(in_channels, 4 * in_channels, 1, 1, 0, bias=False),
                                      nn.PReLU(),
                                      nn.PixelShuffle(2),  # old: scale_factor
                                      nn.Conv2d(in_channels, in_channels, 1, 1, 0, bias=False))

            self.up_b = nn.Sequential(nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                                      nn.PReLU(),
                                      nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                      nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))
        else:  # SR
            self.conv = nn.Conv2d(2 * in_channels, in_channels, 1, 1, 0, bias=False)
            self.up_p = nn.Sequential(nn.Conv2d(in_channels, self.factor ** 2 * in_channels, 1, 1, 0, bias=False),
                                      nn.PReLU(),
                                      nn.PixelShuffle(self.factor),
                                      nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))

            self.up_b = nn.Sequential(nn.Conv2d(in_channels, in_channels, 1, 1, 0),
                                      nn.PReLU(),
                                      nn.Upsample(scale_factor=self.factor, mode='bilinear', align_corners=False),
                                      nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        """
        x: B, L = H*W, C
        """
        if type(self.input_resolution) == int:
            H = self.input_resolution
            W = self.input_resolution

        elif type(self.input_resolution) == tuple:
            H, W = self.input_resolution

        B, L, C = x.shape
        x = x.view(B, H, W, C)  # B, H, W, C
        x = x.permute(0, 3, 1, 2)  # B, C, H, W
        x_p = self.up_p(x)  # pixel shuffle
        x_b = self.up_b(x)  # bilinear  # (h w)->(2*h,2*w)
        out = self.conv(torch.cat([x_p, x_b], dim=1))  # C-> 2*C
        out = out.permute(0, 2, 3, 1)  # B, H, W, C
        if self.factor == 2:
            out = out.view(B, -1, C // 2)

        return out


class BasicLayer(nn.Module):

    def __init__(self, dim, input_resolution, depth, norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks

        self.blocks = nn.ModuleList([
            DualTransformerBlock(dim, token_mlp="mix")
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class BasicLayer_up(nn.Module):

    def __init__(self, dim, input_resolution, depth, upsample=None, use_checkpoint=False):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.blocks = nn.ModuleList([
            DualTransformerBlock(dim, token_mlp="mix")
            for i in range(depth)])

        # patch merging layer
        if upsample is not None:
            self.upsample = UpSample(input_resolution, in_channels=dim, scale_factor=2)  # scale_factor=2
        else:
            self.upsample = None

    def forward(self, x):

        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class PatchEmbed(nn.Module):
    r""" Image to Patch Embedding

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)  # output: B * [(H/P)*(W/P)] * C
        if self.norm is not None:
            x = self.norm(x)
        return x


class DAPT_SESR_SR(nn.Module):
    def __init__(self, opt):
        super(DAPT_SESR_SR, self).__init__()
        self.scale = opt['SCALE']
        self.img_size = [i // self.scale for i in opt['HR_SIZE']]
        self.in_chans = opt['IN_CHANS']
        self.out_chans = opt['OUT_CHANS']
        self.patch_size = opt['PATCH_SIZE']
        self.depths = opt['DEPTH_EN']
        self.num_layers = len(self.depths)
        self.embed_dim = opt['EMB_DIM']
        self.ape = opt['APE']
        self.patch_norm = opt['PATCH_NORM']
        self.num_features = int(self.embed_dim * 2 ** (self.num_layers - 1))
        self.num_features_up = int(self.embed_dim * 2)
        self.mlp_ratio = opt['MLP_RATIO']
        self.qkv_bias = opt['QKV_BIAS']
        self.qk_scale = opt['QK_SCALE']
        self.num_heads = opt['HEAD_NUM']
        self.window_size = opt['WIN_SIZE']
        self.drop_rate = opt['DROP_RATE']
        self.drop_path_rate = opt['DROP_PATH_RATE']
        self.attn_drop_rate = opt['ATTN_DROP_RATE']
        self.use_checkpoint = opt['USE_CHECKPOINTS']
        self.fuse_style = opt['FUSE_STYLE']
        self.prelu = nn.PReLU()
        self.norm_layer = nn.LayerNorm
        self.conv_first = nn.Conv2d(in_channels=self.in_chans, out_channels=self.embed_dim, kernel_size=3, stride=1,
                                    padding=1)
        # fuse degrade image and transmission image
        if self.fuse_style == "Add":
            self.degrade_tm_fuse = Add_fuse(3, if_trans=False)
        elif self.fuse_style == "Mul":
            self.degrade_tm_fuse = Mul_fuse(3)
        else:
            self.degrade_tm_fuse = Concat_fuse(4, input_resolution=(int(256 / self.scale), int(256 / self.scale)),
                                               num_heads=1, window_size=8,
                                               mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                                               drop_path=0., norm_layer=nn.LayerNorm, if_trans=True,
                                               use_checkpoint=self.use_checkpoint)

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=self.img_size, patch_size=self.patch_size, in_chans=self.embed_dim, embed_dim=self.embed_dim,
            norm_layer=self.norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, self.embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=self.drop_rate)

        # build encoder and bottleneck layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(dim=int(self.embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=self.depths[i_layer],
                               norm_layer=self.norm_layer,

                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=self.use_checkpoint)
            self.layers.append(layer)

        # build decoder layers
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        # skip connect
        self.size = 8

        for i_layer in range(self.num_layers):
            concat_linear = nn.Conv2d(2 * int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                      int(self.embed_dim * 2 ** (
                                              self.num_layers - 1 - i_layer)), kernel_size=1, bias=False)

            if i_layer == 0:
                layer_up = UpSample(input_resolution=patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                    in_channels=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                    scale_factor=2)
            else:
                layer_up = BasicLayer_up(dim=int(self.embed_dim * 2 ** (self.num_layers - 1 - i_layer)),
                                         input_resolution=(
                                             patches_resolution[0] // (2 ** (self.num_layers - 1 - i_layer)),
                                             patches_resolution[1] // (2 ** (self.num_layers - 1 - i_layer))),
                                         depth=self.depths[(self.num_layers - 1 - i_layer)],
                                         upsample=UpSample if (i_layer < self.num_layers - 1) else None,
                                         use_checkpoint=self.use_checkpoint)
            self.layers_up.append(layer_up)
            self.concat_back_dim.append(concat_linear)

        self.norm = self.norm_layer(self.num_features)
        self.norm_up = self.norm_layer(self.embed_dim)

        # SR_upsample
        self.up_sr = UpSample(
            input_resolution=(self.img_size[0] // self.patch_size, self.img_size[1] // self.patch_size),
            in_channels=self.embed_dim, scale_factor=2 * self.scale)
        self.output_SR = nn.Conv2d(in_channels=self.embed_dim, out_channels=self.out_chans, kernel_size=3, stride=1,
                                   padding=1, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    # Encoder and Bottleneck
    def forward_features(self, x):
        residual = x
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        x_downsample = []

        for layer in self.layers:
            x_downsample.append(x)  # concat
            x = layer(x)

        x = self.norm(x)  # B L C

        return x, residual, x_downsample

    # Dencoder and Skip connection
    def forward_up_features(self, x, x_downsample):
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:
                x = layer_up(x)
            else:
                x = torch.cat([x, x_downsample[3 - inx]], -1)  # concat last dimension
                _, HW, _ = x.shape
                h = int(math.sqrt(HW))
                x = rearrange(x, "b (h w) c->b c h w", h=h)
                x = self.concat_back_dim[inx](x)
                x = rearrange(x, "b c h w->b (h w) c")
                x = layer_up(x)

        x = self.norm_up(x)  # B L C

        return x

    def up_SR(self, x):
        x = self.up_sr(x)
        x = x.permute(0, 3, 1, 2)  # B,C,H,W
        return x

    def forward(self, x):
        if self.in_chans == 1:
            x = x.repeat(1, 3, 1, 1)
        # x = self.degrade_tm_fuse(x[:, 0:3, :, :], x[:, 3:6, :, :])
        x = self.conv_first(x[:, 0:3, :, :])

        x, residual, x_downsample = self.forward_features(x)
        x = self.forward_up_features(x, x_downsample)  # dim=32
        y_SR = self.up_SR(x)
        out_SR = self.output_SR(y_SR)
        return out_SR
