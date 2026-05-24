"""
DA-MUSIC 网络结构：包含伪协方差估计 (GRU)、EVD、
子空间选择器、MUSIC 谱计算、DOA 回归及信源数分类器。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DA_MUSIC(nn.Module):
    """
    输入: X : (B, 2*M, T)
    输出: doa_pred : (B, M-1)  预测角度 (度)
          sn_logits: (B, K_max) 信源数 logits (对应类别 1..K_max)
    其中 M 为阵元数 (16)，K_max 为最大信源数 (5)。
    """
    def __init__(self, M=16, T=200, hidden_size=256, grid_size=121, K_max=5):
        super().__init__()
        self.M = M
        self.K_max = K_max
        self.grid_size = grid_size

        # ---------- 1. GRU 伪协方差估计 ----------
        self.gru = nn.GRU(input_size=2 * M, hidden_size=hidden_size,
                          num_layers=1, batch_first=True)
        self.fc_cov = nn.Linear(hidden_size, 2 * M * M)   # 映射到实虚部堆叠

        # ---------- 2. 子空间选择器 (MLP) ----------
        self.subspace_mlp = nn.Sequential(
            nn.Linear(M, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, M),
            nn.Sigmoid()                          # 输出权重 q, (B, M)
        )

        # ---------- 3. 谱计算固定参数：预计算导向矢量矩阵 ----------
        angles_rad = np.deg2rad(np.linspace(-60, 60, grid_size))   # (grid_size,)
        # 相同阵元编号生成导向矢量 (M, grid_size)
        # A_cont[m, i] = exp(-jπ m sin(θ_i))
        m_idx = np.arange(M).reshape(-1, 1)                       # (M, 1)
        sin_vals = np.sin(angles_rad).reshape(1, -1)               # (1, grid_size)
        A_np = np.exp(-1j * np.pi * m_idx * sin_vals)             # (M, grid_size)
        self.register_buffer('A_cont', torch.from_numpy(A_np).to(torch.complex64))
        # 谱计算时使用的小常数，避免除零
        self.eps = 1e-10

        # ---------- 4. DOA 回归 (峰值查找器) ----------
        self.doa_mlp = nn.Sequential(
            nn.Linear(grid_size, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, M - 1)                   # 输出 M-1 个角度 (度)
        )

        # ---------- 5. 信源数分类器 ----------
        self.sn_classifier = nn.Sequential(
            nn.Linear(M, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, K_max)                   # 输出 K_max 个 logits
        )

    def forward(self, X):
        B = X.size(0)
        # X: (B, 2M, T) -> (B, T, 2M)  (GRU 期望 batch_first=True)
        X_perm = X.permute(0, 2, 1)   # (B, T, 2M)

        # GRU 提取时序特征
        _, h_n = self.gru(X_perm)      # h_n: (1, B, hidden_size)
        h = h_n.squeeze(0)             # (B, hidden_size)

        # 全连接映射到协方差矩阵的实虚部
        cov_flat = self.fc_cov(h)      # (B, 2*M*M)
        cov_flat = cov_flat.view(B, 2 * self.M, self.M)  # (B, 2M, M)

        # 分离实部、虚部，构造复数矩阵 K
        real_part = cov_flat[:, :self.M, :]   # (B, M, M)
        imag_part = cov_flat[:, self.M:, :]   # (B, M, M)
        K = torch.complex(real_part, imag_part)  # (B, M, M)

        # 强制 Hermitian: (K + K^H)/2
        K = 0.5 * (K + torch.conj(K.transpose(-2, -1)))

        # EVD (特征值、特征向量)，torch.linalg.eigh 要求输入是 Hermitian
        eigenvalues, eigenvectors = torch.linalg.eigh(K)  # eigvals: (B, M) 实数; eigvecs: (B, M, M)

        # ---------- 子空间选择器 ----------
        # 输入为特征值 (B, M)，输出权重 q
        q = self.subspace_mlp(eigenvalues)         # (B, M), sigmoid 输出

        # 构造噪声子空间： En = V @ diag(q)，这里使用广播乘法
        # eigenvectors: (B, M, M)；q: (B, M, 1)
        q_expand = q.unsqueeze(1)                  # (B, 1, M)
        En = eigenvectors * q_expand               # (B, M, M) 每列加权

        # ---------- 谱计算 ----------
        # En^H @ A_cont: (B, M, M) -> 先取共轭转置 EnH = En.conj().transpose(-2, -1)  (B, M, M)
        # 得到的 EnH_A = EnH @ A_cont  (B, M, grid_size)
        A = self.A_cont.unsqueeze(0)               # (1, M, grid_size)
        EnH = torch.conj(En).transpose(-2, -1)     # (B, M, M)
        EnH_A = torch.matmul(EnH, A)               # (B, M, grid_size)

        # spectrum = 1 / (sum(|EnH_A|^2, dim=1) + eps)
        spec_raw = torch.sum(torch.abs(EnH_A) ** 2, dim=1)  # (B, grid_size)
        spectrum = 1.0 / (spec_raw + self.eps)               # (B, grid_size)

        # ---------- DOA 回归 ----------
        doa_pred = self.doa_mlp(spectrum)          # (B, M-1)，线性输出角度值

        # ---------- 信源数分类 (梯度阻断) ----------
        eigvals_detach = eigenvalues.detach()      # 阻断梯度
        sn_logits = self.sn_classifier(eigvals_detach)  # (B, K_max)

        return doa_pred, sn_logits, eigenvalues    # 返回特征值备用