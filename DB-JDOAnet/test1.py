"""
test1.py : 绘制五种 DOA 估计方法的 RMSE 随 SNR 变化曲线
条件：ULA M=16, d=λ/2, T=100, 角度 [-10.4°, 10.4°, -20.5°], 蒙特卡洛 1000 次
SNR = -15 ~ 5 dB, 步长 1 dB
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

# 导入各模型（假设文件夹已重命名）
from DB_JDOAnet.net_structure import DBJDOAnet
from DeepCNN.net_structure_CNN import DeepCNN
from DA_MUSIC.net_structure_DA import DA_MUSIC

# 经典方法（ESPRIT 和自定义 MUSIC）
from classic_method import esprit_doa

# ========== 基本参数 ==========
M = 16
d = 0.5
K_true = 3
angles_true = np.array([-10.4, 10.4, -20.5])  # 度

# 蒙特卡洛次数
MC = 1000

# SNR 范围
snr_range = np.arange(-15, 6, 1)

# 角度网格（用于 MUSIC 和 DeepCNN）
grid_size = 121
angle_grid = np.linspace(-60, 60, grid_size)

# 设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========== 加载模型 ==========
# DB-JDOAnet
db_model = DBJDOAnet(M=M, K_max=5).to(device)
db_model.load_state_dict(torch.load('DB_JDOAnet/checkpoints/db_jdoanet.pth', map_location=device))
db_model.eval()

# DeepCNN
cnn_model = DeepCNN(M=M, grid_size=grid_size).to(device)
cnn_model.load_state_dict(torch.load('DeepCNN/checkpoints/deepcnn.pth', map_location=device))
cnn_model.eval()

# DA-MUSIC
dam_model = DA_MUSIC(M=M, T=100, hidden_size=256, grid_size=grid_size, K_max=5).to(device)
dam_model.load_state_dict(torch.load('DA_MUSIC/checkpoints/da_music.pth', map_location=device))
dam_model.eval()

# ========== 信号生成函数 ==========
def generate_signals(angles, M, d, T, snr_db, num_samples):
    """
    生成 num_samples 个独立的接收信号和协方差矩阵。
    返回:
        X_batch: (num_samples, M, T) 复数 ndarray
        R_batch: (num_samples, M, M) 复数协方差矩阵 (已归一化)
    """
    K = len(angles)
    # 导向矢量矩阵 A (M, K)
    m_idx = np.arange(M)
    A = np.exp(-1j * 2 * np.pi * d * np.sin(np.deg2rad(angles)) * m_idx[:, None])  # (M, K)

    # 信噪比线性值
    snr_lin = 10 ** (snr_db / 10)
    noise_power = 1.0 / snr_lin
    noise_std = np.sqrt(noise_power / 2)

    X_batch = np.zeros((num_samples, M, T), dtype=np.complex64)
    R_batch = np.zeros((num_samples, M, M), dtype=np.complex64)

    for i in range(num_samples):
        # 信号：复高斯，功率 1
        S = np.sqrt(0.5) * (np.random.randn(K, T) + 1j * np.random.randn(K, T))
        X_clean = A @ S
        # 噪声
        N = noise_std * (np.random.randn(M, T) + 1j * np.random.randn(M, T))
        X_noisy = X_clean + N
        X_batch[i] = X_noisy
        # 协方差
        R = (X_noisy @ X_noisy.conj().T) / T
        # Frobenius 归一化
        R /= np.linalg.norm(R, 'fro')
        R_batch[i] = R
    return X_batch, R_batch

# ========== MUSIC 估算（取谱前 K 个最高峰值） ==========
def music_topk(R, M, d, angle_grid, K):
    """返回 K 个估计角度（度）"""
    # 特征分解
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, :M - K]  # 噪声子空间

    # 计算谱
    m_idx = np.arange(M)
    spectrum = np.zeros(len(angle_grid))
    for i, theta in enumerate(angle_grid):
        a = np.exp(-1j * 2 * np.pi * d * np.sin(np.deg2rad(theta)) * m_idx)
        spectrum[i] = 1.0 / np.real(a.conj().T @ En @ En.conj().T @ a)
    # 取最大的 K 个索引
    topk_idx = np.argpartition(spectrum, -K)[-K:]
    # 按值降序排序
    sorted_idx = topk_idx[np.argsort(spectrum[topk_idx])[::-1]]
    return angle_grid[sorted_idx]

# ========== 计算 RMSE（排序后直接比较） ==========
def calc_rmse(pred_angles_batch, true_angles):
    """
    pred_angles_batch: (num_samples, K) 估计角度（度）
    true_angles: (K,) 真实角度
    """
    num_samples = pred_angles_batch.shape[0]
    squared_errors = []
    for i in range(num_samples):
        pred_sort = np.sort(pred_angles_batch[i])
        true_sort = np.sort(true_angles)
        err = pred_sort - true_sort
        squared_errors.append(np.sum(err ** 2))
    mse = np.mean(squared_errors) / K_true
    return np.sqrt(mse)

# ========== 主循环 ==========
rmse_db = np.zeros(len(snr_range))
rmse_cnn = np.zeros(len(snr_range))
rmse_dam = np.zeros(len(snr_range))
rmse_music = np.zeros(len(snr_range))
rmse_esprit = np.zeros(len(snr_range))

for idx, snr in enumerate(snr_range):
    print(f'正在处理 SNR = {snr} dB ...')

    # 生成 MC 组数据
    X_batch, R_batch = generate_signals(angles_true, M, d, T=100, snr_db=snr, num_samples=MC)

    # ----- DB-JDOAnet -----
    # 输入: 2 通道 (实部, 虚部)
    X_db = np.stack([np.real(R_batch), np.imag(R_batch)], axis=1)  # (MC, 2, M, M)
    X_db_tensor = torch.from_numpy(X_db).float().to(device)
    with torch.no_grad():
        doa_out_db, _, _ = db_model(X_db_tensor)  # (MC, M)
    pred_db = doa_out_db.cpu().numpy()
    # 排序取前 K
    pred_db_sorted = np.sort(pred_db, axis=1)[:, :K_true]
    rmse_db[idx] = calc_rmse(pred_db_sorted, angles_true)

    # ----- DeepCNN -----
    # 输入: 3 通道 (实部, 虚部, 相位)
    X_cnn = np.stack([np.real(R_batch), np.imag(R_batch), np.angle(R_batch)], axis=1)  # (MC, 3, M, M)
    X_cnn_tensor = torch.from_numpy(X_cnn).float().to(device)
    with torch.no_grad():
        probs_cnn = cnn_model(X_cnn_tensor)  # (MC, grid_size)
    topk_idx = np.argpartition(probs_cnn.cpu().numpy(), -K_true, axis=1)[:, -K_true:]
    pred_cnn = angle_grid[topk_idx]
    # 排序后计算 RMSE
    pred_cnn_sorted = np.sort(pred_cnn, axis=1)
    rmse_cnn[idx] = calc_rmse(pred_cnn_sorted, angles_true)

    # ----- DA-MUSIC -----
    # 输入: 时域信号 (2M, T)
    X_dam = np.concatenate([np.real(X_batch), np.imag(X_batch)], axis=1)  # (MC, 2M, T)
    X_dam_tensor = torch.from_numpy(X_dam).float().to(device)
    with torch.no_grad():
        doa_out_dam, _, _ = dam_model(X_dam_tensor)  # (MC, M-1)
    pred_dam = doa_out_dam.cpu().numpy()
    # 取前 K 个
    # 注意：DA-MUSIC 的输出可能未排序，但根据训练它前 K 个对应于真实角度（按某种顺序）
    # 我们直接取前 K 个，然后与真实角度计算排序 RMSE（因为具体顺序不确定）
    pred_dam_ks = pred_dam[:, :K_true]
    rmse_dam[idx] = calc_rmse(pred_dam_ks, angles_true)

    # ----- MUSIC -----
    music_preds = np.array([music_topk(R_batch[i], M, d, angle_grid, K_true) for i in range(MC)])
    music_preds_sorted = np.sort(music_preds, axis=1)
    rmse_music[idx] = calc_rmse(music_preds_sorted, angles_true)

    # ----- ESPRIT -----
    esprit_preds = np.array([esprit_doa(R_batch[i], M, d, K=K_true) for i in range(MC)])
    esprit_preds_sorted = np.sort(esprit_preds, axis=1)
    rmse_esprit[idx] = calc_rmse(esprit_preds_sorted, angles_true)

# ========== 绘图 ==========
plt.figure(figsize=(12, 8))
plt.semilogy(snr_range, rmse_db, 'o-', label='DB-JDOAnet',linewidth=2, markersize=8,clip_on=False)
plt.semilogy(snr_range, rmse_cnn, 's--', label='DeepCNN',linewidth=2, markersize=8,clip_on=False)
plt.semilogy(snr_range, rmse_dam, '^-.', label='DA-MUSIC',linewidth=2, markersize=8,clip_on=False)
plt.semilogy(snr_range, rmse_music, 'd:', label='MUSIC',linewidth=2, markersize=8,clip_on=False)
plt.semilogy(snr_range, rmse_esprit, 'v-', label='ESPRIT',linewidth=2, markersize=8,clip_on=False)
plt.xlim(-15,5)
plt.xticks(np.arange(-15, 6, 1))
plt.xlabel('SNR(dB)')
plt.ylabel('RMSE(degrees)')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig('rmse_vs_snr.png', dpi=300)
plt.show()
