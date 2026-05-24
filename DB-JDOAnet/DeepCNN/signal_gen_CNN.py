import numpy as np
import torch
from torch.utils.data import Dataset

# ---------- 基础信号生成器（与 DB‑JDOAnet 完全相同） ----------
class ArraySignalGenerator:
    def __init__(self, M=16, d_lambda=0.5, angle_range=(-60, 60), min_sep=3, K_max=5):
        self.M = M
        self.d_lambda = d_lambda
        self.angle_range = angle_range
        self.min_sep = min_sep
        self.K_max = K_max

    def generate_angles(self, K):
        angles = []
        while len(angles) < K:
            new_angle = np.random.uniform(*self.angle_range)
            if all(abs(new_angle - a) >= self.min_sep for a in angles):
                angles.append(new_angle)
        return np.sort(angles)

    def steering_vector(self, theta_deg):
        theta_rad = np.deg2rad(theta_deg)
        m = np.arange(self.M)
        phase = -1j * 2 * np.pi * self.d_lambda * m * np.sin(theta_rad)
        return np.exp(phase).reshape(-1, 1)

    def array_manifold(self, thetas):
        return np.hstack([self.steering_vector(t) for t in thetas])

    def generate_sample(self, K, SNR_dB, T):
        thetas = self.generate_angles(K)
        S = np.sqrt(0.5) * (np.random.randn(K, T) + 1j * np.random.randn(K, T))
        A = self.array_manifold(thetas)
        X_clean = A @ S

        SNR_linear = 10 ** (SNR_dB / 10)
        noise_power = 1.0 / SNR_linear
        noise_std = np.sqrt(noise_power / 2)
        N = noise_std * (np.random.randn(self.M, T) + 1j * np.random.randn(self.M, T))

        X_noisy = X_clean + N
        R_hat = (X_noisy @ X_noisy.conj().T) / T
        norm = np.linalg.norm(R_hat, 'fro')
        return R_hat / norm, thetas, K


# ---------- DB‑JDOAnet 使用的数据集（保持不变） ----------
class DBJDOADataset(Dataset):
    def __init__(self, M=16, snr_list=None, T_list=None, K_list=None,
                 samples_per_param=2000, angle_range=(-60, 60), min_sep=3,
                 K_max=5, mode='train', val_size=15000):
        self.generator = ArraySignalGenerator(M=M, angle_range=angle_range,
                                              min_sep=min_sep, K_max=K_max)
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
        R, thetas, K = self.generator.generate_sample(K, snr, T)
        real = np.real(R).astype(np.float32)
        imag = np.imag(R).astype(np.float32)
        X_in = np.stack([real, imag], axis=0)          # (2, M, M)
        X_target = X_in.copy()                         # 对于 DB‑JDOAnet，重建目标可以就是自身
        return (torch.from_numpy(X_in),
                torch.from_numpy(X_target),
                torch.from_numpy(thetas),
                K)


# ---------- DeepCNN 专用数据集（复用相同 Generator 和参数） ----------
class DeepCNNDataset(Dataset):
    """
    与 DBJDOADataset 使用完全相同的信号生成逻辑和参数组合，
    但输出改为 DeepCNN 所需的三通道输入和 one‑hot 标签。
    """
    def __init__(self, M=16, snr_list=None, T_list=None, K_list=None,
                 samples_per_param=2000, angle_range=(-60, 60), min_sep=3,
                 grid_size=121, mode='train', val_size=15000):
        self.generator = ArraySignalGenerator(M=M, angle_range=angle_range,
                                              min_sep=min_sep, K_max=max(K_list) if K_list else 5)
        # 以下参数完全复制 DBJDOADataset 的默认值，保证数据分布一致
        if snr_list is None:
            snr_list = [-15, -12, -9, -6, -3, 0]
        if T_list is None:
            T_list = [20, 50, 100, 200, 500]
        if K_list is None:
            K_list = [1, 2, 3]   # DeepCNN 训练只用到 K=1,2,3

        self.grid_size = grid_size
        self.angle_grid = np.linspace(-60, 60, grid_size)  # 121个点，间距1°

        self.configs = []
        for K in K_list:
            for snr in snr_list:
                for T in T_list:
                    for _ in range(samples_per_param):
                        self.configs.append((K, snr, T))

        if mode == 'val':
            np.random.seed(42)          # 固定种子保证验证集与 DBJDOADataset 完全一致
            np.random.shuffle(self.configs)
            self.configs = self.configs[:val_size]
        else:
            np.random.shuffle(self.configs)

    def __len__(self):
        return len(self.configs)

    def _angle_to_onehot(self, angles):
        """将真实角度映射到最近网格点，生成 one‑hot 向量"""
        label = np.zeros(self.grid_size, dtype=np.float32)
        for a in angles:
            idx = np.argmin(np.abs(self.angle_grid - a))
            label[idx] = 1.0
        return label

    def __getitem__(self, idx):
        K, snr, T = self.configs[idx]
        R, thetas, K = self.generator.generate_sample(K, snr, T)

        # 三通道：实部、虚部、相位
        real = np.real(R).astype(np.float32)
        imag = np.imag(R).astype(np.float32)
        phase = np.angle(R).astype(np.float32)
        X_in = np.stack([real, imag, phase], axis=0)        # (3, M, M)

        label = self._angle_to_onehot(thetas)

        return (torch.from_numpy(X_in),
                torch.from_numpy(label),
                torch.from_numpy(thetas),
                K)