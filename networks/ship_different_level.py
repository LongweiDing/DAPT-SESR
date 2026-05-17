import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
import math


class Cross_Attention(nn.Module):
    def __init__(self, key_channels, value_channels, height, width, head_count=1):
        super().__init__()
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels
        self.height = height
        self.width = width

        self.reprojection = nn.Conv2d(value_channels, 2 * value_channels, 1)
        self.norm = nn.LayerNorm(2 * value_channels)

    # x2 should be higher-level representation than x1
    def forward(self, x1, x2):
        B, N, D = x1.size()  # (Batch, Tokens, Embedding dim)

        # Re-arrange into a (Batch, Embedding dim, Tokens)
        keys = x2.transpose(1, 2)
        queries = x2.transpose(1, 2)
        values = x1.transpose(1, 2)
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count

        attended_values = []
        for i in range(self.head_count):
            key = F.softmax(keys[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=2)
            query = F.softmax(queries[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=1)
            value = values[:, i * head_value_channels: (i + 1) * head_value_channels, :]
            context = key @ value.transpose(1, 2)  # dk*dv
            attended_value = context.transpose(1, 2) @ query  # n*dv
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1).reshape(B, D, self.height, self.width)
        reprojected_value = self.reprojection(aggregated_values).reshape(B, 2 * D, N).permute(0, 2, 1)
        reprojected_value = self.norm(reprojected_value)

        return reprojected_value


class CrossAttentionBlock(nn.Module):
    """
    Input ->    x1:[B, N, D] - N = H*W
                x2:[B, N, D]
    Output -> y:[B, N, D]
    D is half the size of the concatenated input (x1 from a lower level and x2 from the skip connection)
    """

    def __init__(self, in_dim, key_dim, value_dim, height, width, head_count=1, token_mlp="mix"):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.H = height
        self.W = width
        self.attn = Cross_Attention(key_dim, value_dim, height, width, head_count=head_count)
        # self.norm2 = nn.LayerNorm((in_dim * 2))
        self.norm2 = nn.LayerNorm(in_dim)
        self.norm3 = nn.LayerNorm(in_dim * 2)

        self.mlp = MixFFN_skip(in_dim * 2, int(in_dim))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        norm_1 = self.norm1(x1)
        norm_2 = self.norm1(x2)

        attn = self.attn(norm_1, norm_2)
        # attn = Rearrange('b (h w) d -> b h w d', h=self.H, w=self.W)(attn)

        # residual1 = Rearrange('b (h w) d -> b h w d', h=self.H, w=self.W)(x1)
        # residual2 = Rearrange('b (h w) d -> b h w d', h=self.H, w=self.W)(x2)
        residual = torch.cat([x1, x2], dim=2)
        tx = residual + attn
        t = self.norm3(tx)
        mx = tx + self.mlp(t, self.H, self.W)
        return mx


class EfficientAttention(nn.Module):
    """
    input  -> x:[B, D, H, W]
    output ->   [B, D, H, W]

    in_channels:    int -> Embedding Dimension
    key_channels:   int -> Key Embedding Dimension,   Best: (in_channels)
    value_channels: int -> Value Embedding Dimension, Best: (in_channels or in_channels//2)
    head_count:     int -> It divides the embedding dimension by the head_count and process each part individually

    Conv2D # of Params:  ((k_h * k_w * C_in) + 1) * C_out)
    """

    def __init__(self, in_channels, key_channels, value_channels, head_count=1):
        super().__init__()
        self.in_channels = in_channels
        self.key_channels = key_channels
        self.head_count = head_count
        self.value_channels = value_channels

        self.keys = nn.Conv2d(in_channels, key_channels, 1)
        self.queries = nn.Conv2d(in_channels, key_channels, 1)
        self.values = nn.Conv2d(in_channels, value_channels, 1)
        self.reprojection = nn.Conv2d(value_channels, in_channels, 1)

    def forward(self, input_):
        n, _, h, w = input_.size()

        keys = self.keys(input_).reshape((n, self.key_channels, h * w))
        queries = self.queries(input_).reshape(n, self.key_channels, h * w)
        values = self.values(input_).reshape((n, self.value_channels, h * w))

        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count

        attended_values = []
        for i in range(self.head_count):
            key = F.softmax(keys[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=2)

            query = F.softmax(queries[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=1)

            value = values[:, i * head_value_channels: (i + 1) * head_value_channels, :]

            context = key @ value.transpose(1, 2)  # dk*dv
            attended_value = (context.transpose(1, 2) @ query).reshape(n, head_value_channels, h, w)  # n*dv
            attended_values.append(attended_value)

        aggregated_values = torch.cat(attended_values, dim=1)
        attention = self.reprojection(aggregated_values)

        return attention


class ChannelAttention(nn.Module):
    """
    Input -> x: [B, N, C]
    Output -> [B, N, C]
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0, proj_drop=0):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        """x: [B, N, C]"""
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        # -------------------
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).permute(0, 3, 1, 2).reshape(B, N, C)
        # ------------------
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor, H, W) -> torch.Tensor:
        B, N, C = x.shape
        tx = x.transpose(1, 2).view(B, C, H, W)
        conv_x = self.dwconv(tx)
        return conv_x.flatten(2).transpose(1, 2)


class MixFFN_skip(nn.Module):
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


class PatchExpand(nn.Module):
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()
        self.norm = norm_layer(dim // dim_scale)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        # print("x_shape-----",x.shape)
        H = self.input_resolution
        W = H
        x = self.expand(x)

        B, L, C = x.shape
        # print(x.shape)
        assert L == H * W, "input feature has wrong size"

        x = x.view(B, H, W, C)
        x = rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=2, p2=2, c=C // 4)
        x = x.view(B, -1, C // 4)
        x = self.norm(x.clone())

        return x


class Fusion(nn.Module):
    """
    input: x1 (B HW C),x2 (B HW C)  (8,3,256,256)
    output : cond (B C H W)  initial idea
    """

    def __init__(self, patch_size, dims, key_dim, value_dim, head_count, token_mlp_mode):
        super().__init__()
        self.dims = dims
        out_dim = 3
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.patch_size = patch_size
        self.expand = PatchExpand(patch_size//2, dims*2, dim_scale=2,norm_layer=nn.LayerNorm)
        # dowmsample
        #         [16,4096,24   # H 64
        #         16,1024,48
        #         16,256,96
        #         16,64,192]  B,HW,C
        #  expand x1 to the same dimensions as x2
        self.x1_linear = nn.Linear(dims, dims * 2)  # can the function of convolution better?
        self.cross_attn = CrossAttentionBlock(
            self.dims, self.key_dim, self.value_dim, self.patch_size, self.patch_size, head_count, token_mlp_mode
        )
        self.concat_linear = nn.Linear(2 * dims, dims)
        self.convs = nn.Conv2d(2 * dims, dims, 1)

    def forward(self, x1, x2=None):
        # b, hw, c = x1.shape
        x2= self.expand(x2)
        # x2 = rearrange(x2, "b hw c-> b c hw", b=b, c=c)
        # x1 = rearrange(x1, "b hw c-> b c hw", b=b, c=c)
        # x2 = x2.view(b, -1, c)  # b h*w c
        out = self.concat_linear(self.cross_attn(x1, x2))
        # temp = self.cross_attn(x1, x2)  # B HW 2C
        # b, hw, c = temp.shape
        # h = int(math.sqrt(hw))
        # temp_ = rearrange(temp, "b (h w) c->b c h w", b=b, c=c, h=h, w=h)
        # out = self.convs(temp_)
        # # out = self.cross_attn(x1, x2)
        # out = rearrange(out, "b c h w-> b (h w) c", h=h, w=h)
        return out


from PIL import Image
# import torch
import numpy as np
import torchvision.transforms.functional as TF

#
# img1 = Image.open(r"D:\python_project\pytorch_data\torchvision\UIEB\train_data\input\3_img_.png")
# img2 = Image.open(r"D:\python_project\pytorch_data\torchvision\UIEB\train_data\target\3_img_.png")
# #
# tensor_img1 = torch.tensor(np.array(img1)).permute(2, 0, 1)
# tensor_img2 = torch.tensor(np.array(img2)).permute(2, 0, 1)
# # tensor_img3 = torch.zeros(3, 256, 256).to(torch.float)
# x11 = TF.resize(tensor_img1, [8, 8])
# x22 = TF.resize(tensor_img2, [16, 16])  # as the x2  b 16*16 96
# feature_fusion = Fusion(16, 96, 96, 96, head_count=1, token_mlp_mode="mix_skip")
# x1 = torch.unsqueeze(x11, 0).to(torch.float)
# x2 = torch.unsqueeze(x22, 0).to(torch.float)

# b, c, h, w = x1.shape
# conv1 = nn.Conv2d(3, 192, 1)
# conv2 = nn.Conv2d(3, 96, 1)
# x1_2 = conv1(x1)
# x2_2 = conv2(x2)
#
# x1_ = rearrange(x1_2, "b c h w->b (h w) c")
# x2_ = rearrange(x2_2, "b c h w->b (h w) c")
#
# output = feature_fusion(x1_, x2_)
# a = torch.cat([x11[0], x22[0], tensor_img3], dim=2)
# b = torch.cat([x11[0], x22[0], output[0]], dim=2)
# img = torch.cat([a, b], dim=1)
# # TF.to_pil_image(x11).show()
# TF.to_pil_image(x22).show()
# TF.to_pil_image(img).show()
# print(output.shape)


# expand = PatchExpand(8, 192, dim_scale=2,
# #                      norm_layer=nn.LayerNorm)  # input_resolution=input_size, dim=out_dim, dim_scale=2, norm_layer=norm_layer
#
# print(expand(x1_).shape)
