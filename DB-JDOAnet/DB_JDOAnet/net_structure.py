"""
网络结构定义：DB-JDOAnet 完整模型。
"""

import torch
import torch.nn as nn


# ---------- 自编码器去噪模块 ----------
class AutoencoderDenoising(nn.Module):
    """
    自编码器去噪模块，带跳跃连接。

    输入:  X_in : Tensor, shape (B, 2, M, M)
    输出:  X_denoised : Tensor, shape (B, 2, M, M)
    """
    def __init__(self, M=16):
        super().__init__()
        # 编码器 (三次 2x2 池化，M=16 时最终尺寸 2x2)
        self.enc_conv1 = self._enc_block(2, 32)
        self.pool1 = nn.MaxPool2d(2)
        self.enc_conv2 = self._enc_block(32, 64)
        self.pool2 = nn.MaxPool2d(2)
        self.enc_conv3 = self._enc_block(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        # 瓶颈层：128 -> 256 -> 128，不改变空间尺寸
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        # 解码器 + 跳跃连接
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv3 = self._dec_block(128 + 128, 128)   # skip3(128) + b(128)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv2 = self._dec_block(128 + 64, 64)     # dec_conv3(128) + skip2(64)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec_conv1 = self._dec_block(64 + 32, 32)      # dec_conv2(64) + skip1(32)

        self.final_conv = nn.Conv2d(32, 2, kernel_size=3, padding=1)

    def _enc_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def _dec_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # 编码器
        e1 = self.enc_conv1(x)       # (B,32,M,M)
        p1 = self.pool1(e1)          # (B,32,M/2,M/2)
        e2 = self.enc_conv2(p1)      # (B,64,M/2,M/2)
        p2 = self.pool2(e2)          # (B,64,M/4,M/4)
        e3 = self.enc_conv3(p2)      # (B,128,M/4,M/4)
        p3 = self.pool3(e3)          # (B,128,M/8,M/8)

        # 瓶颈
        b = self.bottleneck(p3)      # (B,128,M/8,M/8)

        # 解码器 (逐步上采样并拼接skip)
        d3 = self.up3(b)             # (B,128,M/4,M/4)
        d3 = torch.cat([d3, e3], 1)  # (B,256,M/4,M/4)
        d3 = self.dec_conv3(d3)      # (B,128,M/4,M/4)

        d2 = self.up2(d3)            # (B,128,M/2,M/2)
        d2 = torch.cat([d2, e2], 1)  # (B,192,M/2,M/2)
        d2 = self.dec_conv2(d2)      # (B,64,M/2,M/2)

        d1 = self.up1(d2)            # (B,64,M,M)
        d1 = torch.cat([d1, e1], 1)  # (B,96,M,M)
        d1 = self.dec_conv1(d1)      # (B,32,M,M)

        out = self.final_conv(d1)    # (B,2,M,M)
        return out


# ---------- 残差块 ----------
class ResidualBlock(nn.Module):
    """
    残差块 (两个3x3卷积+BN+ReLU, 跳跃连接)。

    输入:  x : (B, channels, H, W)
    输出:  out : (B, channels, H, W)
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu2(out)
        return out


# ---------- 通道注意力 ----------
class ChannelAttention(nn.Module):
    """
    通道注意力模块 (CBAM 风格的通道注意力)。

    输入:  x : (B, C, H, W)
    输出:  x_weighted : (B, C, H, W)
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        avg_out = self.mlp(avg_out)
        max_out = self.mlp(max_out)
        weight = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * weight


# ---------- 空间注意力 ----------
class SpatialAttention(nn.Module):
    """
    空间注意力模块。

    输入:  x : (B, C, H, W)
    输出:  x_weighted : (B, C, H, W)
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)      # (B,1,H,W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)    # (B,1,H,W)
        att = torch.cat([avg_out, max_out], dim=1)        # (B,2,H,W)
        weight = self.sigmoid(self.conv(att))             # (B,1,H,W)
        return x * weight


# ---------- 深度特征提取器 ----------
class DeepFeatureExtractor(nn.Module):
    """
    深度特征提取模块 (初始卷积 + 残差块 + 通道注意力 + 空间注意力 + GAP)。

    输入:  x_denoised : Tensor, shape (B, 2, M, M)
    输出:  f : Tensor, shape (B, 256)
    """
    def __init__(self, in_ch=2, base_ch=256):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True)
        )
        self.resblocks = nn.Sequential(*[ResidualBlock(base_ch) for _ in range(4)])
        self.channel_att = ChannelAttention(base_ch)
        self.spatial_att = SpatialAttention(kernel_size=7)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.initial_conv(x)    # (B,256,M,M)
        x = self.resblocks(x)       # (B,256,M,M)
        x = self.channel_att(x)     # (B,256,M,M)
        x = self.spatial_att(x)     # (B,256,M,M)
        x = self.gap(x)             # (B,256,1,1)
        f = x.view(x.size(0), -1)   # (B,256)
        return f


# ---------- DOA 估计分支 ----------
class DOABranch(nn.Module):
    """
    DOA 估计分支 (回归，输出 M 个原始角度值)。

    输入:  f : Tensor, shape (B, 256)
    输出:  doa_out : Tensor, shape (B, M)   (未排序)
    """
    def __init__(self, in_dim=256, M=16, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.fc3 = nn.Linear(64, M)

    def forward(self, f):
        out = self.fc1(f)
        out = self.fc2(out)
        out = self.fc3(out)         # (B, M)
        return out


# ---------- 信源数估计分支 ----------
class SNBranch(nn.Module):
    """
    信源数估计分支 (分类，输出 K_max 个 logits)。

    输入:  f_detached : Tensor, shape (B, 256)   (已 detach，梯度不回传至主干)
    输出:  logits : Tensor, shape (B, K_max)    对应类别 1..K_max
    """
    def __init__(self, in_dim=256, K_max=5, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.fc3 = nn.Linear(64, K_max)

    def forward(self, f_detached):
        out = self.fc1(f_detached)
        out = self.fc2(out)
        out = self.fc3(out)         # (B, K_max)
        return out


# ---------- 完整网络 ----------
class DBJDOAnet(nn.Module):
    """
    完整 DB-JDOAnet 模型。

    输入:  X_in : Tensor, shape (B, 2, M, M)  归一化含噪协方差矩阵
    输出:
        doa_out   : Tensor, shape (B, M)       原始角度预测 (需后处理排序)
        sn_logits : Tensor, shape (B, K_max)   信源数 logits (类别 1..K_max)
        denoised  : Tensor, shape (B, 2, M, M) 去噪后协方差张量
    """
    def __init__(self, M=16, K_max=5):
        super().__init__()
        self.autoencoder = AutoencoderDenoising(M=M)
        self.feature_extractor = DeepFeatureExtractor(in_ch=2)
        self.doa_branch = DOABranch(in_dim=256, M=M)
        self.sn_branch = SNBranch(in_dim=256, K_max=K_max)

    def forward(self, X_in):
        denoised = self.autoencoder(X_in)           # (B,2,M,M)
        f = self.feature_extractor(denoised)         # (B,256)
        doa_out = self.doa_branch(f)                # (B,M)
        sn_logits = self.sn_branch(f.detach())      # (B, K_max)
        return doa_out, sn_logits, denoised