import torch
import math
import torch.nn as nn
from einops import rearrange
from einops.layers.torch import Rearrange
from torch.nn import functional as F
from networks.routing_attention import BiLevelRoutingAttention  # cover the efficient attention b h w c


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        B, HW, D = x.shape
        H = int(math.sqrt(HW))
        W = H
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ax = self.act(self.dwconv(self.fc1(x)))
        out = self.fc2(ax)
        return out


class ChannelAttention1(nn.Module):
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
        q, k, v = qkv[0], qkv[1], qkv[2]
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


class DualTransformerBlock(nn.Module):
    """
    Input  -> x (Size: (b, (H*W), c)), H, W
    Output -> (b, (H*W), c)
    """

    def __init__(self, in_dim, scale=1, token_mlp="mix"):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = BiLevelRoutingAttention(dim=in_dim, num_heads=8, n_win=8, qk_dim=None,
                                            qk_scale=None, kv_per_win=4, kv_downsample_ratio=4,
                                            kv_downsample_kernel=None, kv_downsample_mode='ada_avgpool',
                                            topk=4, param_attention="qkvo", param_routing=False,
                                            diff_routing=False, soft_routing=False, side_dwconv=5,
                                            auto_pad=False)
        self.norm2 = nn.LayerNorm(in_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.channel_attn = ChannelAttention1(in_dim)
        self.norm4 = nn.LayerNorm(in_dim)

        self.mlp1 = MixFFN(in_dim, int(in_dim * 4))
        self.mlp2 = MixFFN(in_dim, int(in_dim * 4))

    def forward(self, x):

        B, HW, C = x.shape
        H = int(math.sqrt(HW))
        W = H

        norm1 = self.norm1(x)
        norm1 = Rearrange("b (h w) c -> b h w c", h=H, w=W)(norm1)

        attn = self.attn(norm1)  # B H W C
        attn = Rearrange("b h w c -> b (h w) c")(attn)

        add1 = x + attn
        norm2 = self.norm2(add1)
        mlp1 = self.mlp1(norm2)

        add2 = add1 + mlp1
        norm3 = self.norm3(add2)
        channel_attn = self.channel_attn(norm3)

        add3 = add2 + channel_attn
        norm4 = self.norm4(add3)
        mlp2 = self.mlp2(norm4)

        mx = add3 + mlp2

        return mx

