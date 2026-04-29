import torch
import torch.nn as nn

__all__ = ['SGDS_Stem']


def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    """Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)."""
    default_act = nn.SiLU()  # default activation

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        """Initialize Conv layer with given arguments including activation."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        """Apply convolution, batch normalization and activation to input tensor."""
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))


class CoordAttGate(nn.Module):
    def __init__(self, channels, reduction=32):
        super(CoordAttGate, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, channels // reduction)

        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU()

        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        # 两个方向的池化，把空间信息压缩到通道中
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        # 拼接并进行非线性变换
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        # 拆分回两个方向
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        # 生成水平和垂直权重
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        return identity * a_w * a_h


class SGDS_Stem(nn.Module):
    def __init__(self, c1, c2, c_mid, k=3):
        """
        GGDS_Stem: 双层分组下采样 + 光谱门控
        c1: 输入通道 (8)
        c2: 最终输出通道 (对应原版 Layer 1 的输出，如 128)
        c_mid: 中间层通道 (对应原版 Layer 0 的输出，如 64)
        k: 卷积核大小 (3)
        """
        super().__init__()
        # 确保中间通道和输出通道都能被 8 整除，以保持 groups=8

        assert c_mid % c1 == 0, f"Mid channels {c_mid} must be divisible by input bands {c1}"
        assert c2 % c1 == 0, f"Output channels {c2} must be divisible by input bands {c1}"

        # 1. 第一次分组下采样: 8 -> 64 (s=2)
        # 每个波段分配 64/8 = 8 个独立卷积核
        self.conv1 = nn.Sequential(
            nn.Conv2d(c1, c_mid, kernel_size=k, stride=2, padding=k // 2, groups=c1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True)
        )

        # 2. 第二次分组下采样: 64 -> 128 (s=2)
        # 依然保持 groups=8。此时波段 1 的 8 个通道会映射到新的 128/8 = 16 个通道
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_mid, c2, kernel_size=k, stride=2, padding=k // 2, groups=c1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

        # 3. 光谱门控 (针对 128 个通道进行权值筛选)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4 if c2 > 4 else 1, 1, bias=False),
            nn.BatchNorm2d(c2 // 4 if c2 > 4 else 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2 // 4 if c2 > 4 else 1, c2, 1, bias=False),
            nn.Sigmoid()
        )

        # 4. 最终融合层 (1x1 Conv)
        self.fuse = Conv(c2, c2, k=1, s=1)

    def forward(self, x):
        # 两次分组下采样，信息始终在波段内部流动
        x = self.conv1(x)
        x = self.conv2(x)

        # 门控筛选
        g = self.gate(x)
        # x = x * g
        return  x * g
