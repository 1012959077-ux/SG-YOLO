import torch
import torch.nn as nn
import torch.nn.functional as F
import math

__all__ = ['SCSF']



def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class Conv(nn.Module):
    """Standard conv -> BN -> Act block (SiLU by default)"""
    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):  # for potential fused inference (kept for compatibility)
        return self.act(self.conv(x))



class MS_Attn_Bottleneck(nn.Module):


    def __init__(self, c_in, c_out, r_attn=4, spatial_kernel_sizes=[3, 5, 7], shortcut=True, min_inter_channels=8):

        super().__init__()

        # 计算中间通道数，保证至少为 min_inter_channels
        inter_channels = max(min_inter_channels, int(c_in // r_attn))
        # 分支数量
        n_branches = max(1, len(spatial_kernel_sizes))

        # 构造 spatial branches：depthwise conv -> 1x1 proj
        # 为保证拼接后恰好等于 inter_channels，按 per / last 分配
        per = max(1, inter_channels // n_branches)
        channels_list = [per] * n_branches
        # 调整最后一个分支以补齐差额
        rem = inter_channels - per * n_branches
        if rem > 0:
            # 将差额加到最后一个分支
            channels_list[-1] += rem

        self.spatial_branches = nn.ModuleList()
        for k_size, out_ch in zip(spatial_kernel_sizes, channels_list):
            # depthwise conv (groups=c_in) 保持输入通道 -> 再降维到 out_ch
            branch = nn.Sequential(
                Conv(c_in, c_in, k=k_size, g=c_in, act=True),
                Conv(c_in, out_ch, k=1, act=True)
            )
            self.spatial_branches.append(branch)

        # 融合后的 1x1 conv，输入通道等于 inter_channels（由 channels_list 保证）
        self.spatial_fuse = Conv(inter_channels, inter_channels, k=1, act=True)

        # -------------------
        # ECA-style channel attention (轻量)
        # -------------------
        self.channel_pool = nn.AdaptiveAvgPool2d(1)

        # 动态计算 1D conv kernel size，保证为奇数且至少为 1
        b = 1
        gamma = 2
        # 避免 log(0) 或异常
        if c_in <= 0:
            computed_k = 1
        else:
            t = int(abs((math.log(max(2, c_in), 2) + b) / gamma))  # 用 max(2,c_in) 稳定计算
            computed_k = max(1, t)
        # 保证奇数
        if computed_k % 2 == 0:
            computed_k += 1
        k_size = computed_k

        self.channel_conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)

        # 将经 attention 加权后的通道投影到 inter_channels
        self.channel_proj = Conv(c_in, inter_channels, k=1, act=True)

        # -------------------
        # 融合与输出
        # -------------------
        # fusion_conv 先把 spatial + channel 投影为 c_in 的注意力图通道（与输入 x 对齐）
        # 因为我们后面会把 attention_map 与原始 x 相乘（x * (1 + attn)）
        self.fusion_conv = Conv(inter_channels * 2, c_in, k=1, act=False)  # 输出通道 = c_in
        self.sigmoid = nn.Sigmoid()

        # final_proj: 将调制后的 x (c_in) 投影到 c_out
        self.final_proj = Conv(c_in, c_out, k=1, act=True)

        self.shortcut = shortcut and c_in == c_out

    def forward(self, x):
        B, C, H, W = x.shape

        # 1) spatial branches
        spatial_feats = []
        for branch in self.spatial_branches:
            spatial_feats.append(branch(x))  # 每个为 (B, out_ch_i, H, W)
        spatial_cat = torch.cat(spatial_feats, dim=1)  # (B, inter_channels, H, W)
        spatial_feats_fused = self.spatial_fuse(spatial_cat)  # (B, inter_channels, H, W)

        # 2) channel attention (ECA-like)
        channel_context = self.channel_pool(x)  # (B, C, 1, 1)
        # 变形为 (B, 1, C) 给 Conv1d 使用 (in_channels=1, L=C)
        # 注意：输入给 conv1d 的通道维是 1，序列长度为 C
        cc = channel_context.squeeze(-1).transpose(-1, -2)  # (B, 1, C)
        ch_weights = self.channel_conv1d(cc)  # (B, 1, C)
        ch_weights = ch_weights.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        ch_weights = self.sigmoid(ch_weights)  # (B, C, 1, 1)

        # Apply channel weights (element-wise) then project to inter_channels
        channel_feats_proj = self.channel_proj(x * ch_weights)  # (B, inter_channels, H, W)

        # 3) combine spatial + channel
        combined_feats = torch.cat([spatial_feats_fused, channel_feats_proj], dim=1)  # (B, 2*inter, H, W)

        # fusion_conv -> attention map (通道数 = c_in)，然后 sigmoid
        attention_map = self.sigmoid(self.fusion_conv(combined_feats))  # (B, c_in, H, W)

        # residual-style modulation: x * (1 + attention_map)
        modulated = x * (1.0 + attention_map)

        out = self.final_proj(modulated)  # (B, c_out, H, W)

        # shortcut residual if possible
        if self.shortcut:
            return out + x
        else:
            return out


class SCSF(nn.Module):

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, r_attn=4, spatial_kernel_sizes=[3, 5], min_inter_channels=8):

        super().__init__()
        c_ = int(c2 * e)  # 隐藏通道数（CSP 风格）
        # 两个分支的 1x1 conv
        self.cv1 = Conv(c1, c_, k=1, s=1, act=True)
        self.cv2 = Conv(c1, c_, k=1, s=1, act=True)

        # 堆叠 MS_Attn_Bottleneck
        self.m = nn.Sequential(*[
            MS_Attn_Bottleneck(c_, c_, r_attn=r_attn, spatial_kernel_sizes=spatial_kernel_sizes,
                               shortcut=shortcut, min_inter_channels=min_inter_channels)
            for _ in range(n)
        ])

        # 最终融合 1x1 conv
        self.cv3 = Conv(2 * c_, c2, k=1, s=1, act=True)

    def forward(self, x):
        # split -> branch through m and identity branch -> concat -> cv3
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))

if __name__ == "__main__":
    # 快速 shape 测试：随机 tensor 通道数可改为你中间层的通道
    x = torch.randn(2, 128, 32, 32)  # B, C_in, H, W
    model = SCSF(c1=128, c2=256, n=2, e=0.5, r_attn=4, spatial_kernel_sizes=[3,5])
    y = model(x)
    print("in:", x.shape, "out:", y.shape)