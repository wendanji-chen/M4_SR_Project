import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """
    轻量级 Squeeze-and-Excitation，几乎不增加推理负担，但能增强通道选择性。
    """
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden_channels = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden_channels, 1, bias=True)
        self.fc2 = nn.Conv2d(hidden_channels, channels, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        scale = self.pool(x)
        scale = self.act(self.fc1(scale))
        scale = self.gate(self.fc2(scale))
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积：大幅减少参数量和计算量，专为 M4 等端侧设备设计。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride,
            padding,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=bias)

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out


class MobileDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32, se_reduction=8):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(num_feat, num_grow_ch)
        self.conv2 = DepthwiseSeparableConv(num_feat + num_grow_ch, num_grow_ch)
        self.conv3 = DepthwiseSeparableConv(num_feat + 2 * num_grow_ch, num_grow_ch)
        self.conv4 = DepthwiseSeparableConv(num_feat + 3 * num_grow_ch, num_grow_ch)
        self.conv5 = DepthwiseSeparableConv(num_feat + 4 * num_grow_ch, num_feat)
        self.se = SEBlock(num_feat, reduction=se_reduction)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        x5 = self.se(x5)
        return x5 * 0.2 + x


class MobileRRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32, se_reduction=8):
        super().__init__()
        self.mdb1 = MobileDenseBlock(num_feat, num_grow_ch, se_reduction=se_reduction)
        self.mdb2 = MobileDenseBlock(num_feat, num_grow_ch, se_reduction=se_reduction)
        self.mdb3 = MobileDenseBlock(num_feat, num_grow_ch, se_reduction=se_reduction)

    def forward(self, x):
        out = self.mdb1(x)
        out = self.mdb2(out)
        out = self.mdb3(out)
        return out * 0.2 + x


class MobileSRNet(nn.Module):
    def __init__(
        self,
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=16,
        num_grow_ch=32,
        scale=4,
        se_reduction=8,
    ):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(
            *[
                MobileRRDB(
                    num_feat=num_feat,
                    num_grow_ch=num_grow_ch,
                    se_reduction=se_reduction,
                )
                for _ in range(num_block)
            ]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out
