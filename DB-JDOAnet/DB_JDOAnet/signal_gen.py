"""
信号生成模块：生成ULA接收信号、协方差矩阵、数据集。
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class ArraySignalGenerator:
    """
    生成指定信源数、信噪比、快拍数的样本协方差矩阵。
    """
    def __init__(self, M=16, d_lambda=0.5, angle_range=(-60, 60), min_sep=3, K_max=5):
        """
        Args:
            M: 阵元数
            d_lambda: 阵元间距与波长比 d/λ
            angle_range: 入射角范围 (度)
            min_sep: 最小角度间隔 (度)
            K_max: 最大信源数
        """
        self.M = M
        self.d_lambda = d_lambda
        self.angle_range = angle_range
        self.min_sep = min_sep
        self.K_max = K_max

    def generate_angles(self, K):
        """在角度范围内随机生成K个角度，保证最小间隔"""
        angles = []
        while len(angles) < K:
            new_angle = np.random.uniform(*self.angle_range)
            if all(abs(new_angle - a) >= self.min_sep for a in angles):
                angles.append(new_angle)
        return np.sort(angles)

    def steering_vector(self, theta_deg):
        """
        计算导向矢量 (M×1)
        """
        theta_rad = np.deg2rad(theta_deg)
        m = np.arange(self.M)
        phase = -1j * 2 * np.pi * self.d_lambda * m * np.sin(theta_rad)
        return np.exp(phase).reshape(-1, 1)

    def array_manifold(self, thetas):
        """
        生成阵列流形矩阵 A (M×K)
        """
        return np.hstack([self.steering_vector(t) for t in thetas])

    def generate_sample(self, K, SNR_dB, T):
        """
        生成单个训练样本。

        Returns:
            X_in:       np.ndarray, shape (2, M, M)  归一化含噪协方差（实/虚双通道）
            X_target:   np.ndarray, shape (2, M, M)  归一化干净协方差（用于重建损失）
            thetas:     np.ndarray, shape (K,)       真实角度（升序）
            K:          int                          真实信源数
        """
        thetas = self.generate_angles(K)

        # 信号：独立复高斯，每信源功率 = 1
        S = np.sqrt(0.5) * (np.random.randn(K, T) + 1j * np.random.randn(K, T))  # (K, T)
        A = self.array_manifold(thetas)                                             # (M, K)
        X_clean = A @ S                                                           # (M, T)

        # 加性噪声
        SNR_linear = 10 ** (SNR_dB / 10)
        noise_power = 1.0 / SNR_linear
        noise_std = np.sqrt(noise_power / 2)
        N = noise_std * (np.random.randn(self.M, T) + 1j * np.random.randn(self.M, T))

        X_noisy = X_clean + N

        # 样本协方差矩阵
        R_hat = (X_noisy @ X_noisy.conj().T) / T          # (M, M)
        R_clean = (X_clean @ X_clean.conj().T) / T

        # Frobenius 归一化
        norm_noisy = np.linalg.norm(R_hat, 'fro')
        norm_clean = np.linalg.norm(R_clean, 'fro')
        R_hat_norm = R_hat / norm_noisy
        R_clean_norm = R_clean / norm_clean

        # 构造双通道实值张量
        X_in = np.stack([np.real(R_hat_norm), np.imag(R_hat_norm)], axis=0)      # (2, M, M)
        X_target = np.stack([np.real(R_clean_norm), np.imag(R_clean_norm)], axis=0)

        return X_in.astype(np.float32), X_target.astype(np.float32), \
               thetas.astype(np.float32), K


class DBJDOADataset(Dataset):
    """
    PyTorch Dataset，用于动态生成指定参数组合的训练/验证样本。

    每个样本返回元组: (X_in, X_target, thetas, K)
        X_in:     Tensor, shape (2, M, M)
        X_target: Tensor, shape (2, M, M)
        thetas:   Tensor, shape (K,)   (每个样本长度可能不同)
        K:        int
    """
    def __init__(self, M=16, snr_list=None, T_list=None, K_list=None,
                 samples_per_param=2000, angle_range=(-60, 60), min_sep=3,
                 K_max=5, mode='train', val_size=15000):
        self.generator = ArraySignalGenerator(M=M, angle_range=angle_range,
                                              min_sep=min_sep, K_max=K_max)
        # 默认参数 (与论文一致)
        if snr_list is None:
            snr_list = [-15, -12, -9, -6, -3, 0]
        if T_list is None:
            T_list = [20, 50, 100, 200, 500]
        if K_list is None:
            K_list = [1, 2, 3, 4, 5]

        self.configs = []
        for K in K_list:
            for snr in snr_list:
                for T in T_list:
                    for _ in range(samples_per_param):
                        self.configs.append((K, snr, T))

        # 验证集固定
        if mode == 'val':
            np.random.seed(42)
            np.random.shuffle(self.configs)
            self.configs = self.configs[:val_size]
        else:
            np.random.shuffle(self.configs)

    def __len__(self):
        return len(self.configs)

    def __getitem__(self, idx):
        K, snr, T = self.configs[idx]
        X_in, X_target, thetas, true_K = self.generator.generate_sample(K, snr, T)
        return (torch.from_numpy(X_in),
                torch.from_numpy(X_target),
                torch.from_numpy(thetas),
                true_K)