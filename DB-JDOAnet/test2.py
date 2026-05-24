"""
test2.py : 绘制五种 DOA 估计方法的 RMSE 随快拍数变化曲线
条件：ULA M=16, d=λ/2, SNR=-5dB, 角度 [-10.4°, 10.4°, -20.5°], 蒙特卡洛 1000 次
快拍数 = [20, 50, 100, 200, 500, 1000, 2000]
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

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
SNR_dB = -5                                     # 固定信噪比

# 快拍数列表
T_list = [20, 50, 100, 200, 500, 1000, 2000]

# 蒙特卡洛次数
MC = 1000

# 角度网格（用于 DeepCNN 和 MUSIC）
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

# DA-MUSIC (注意：DA-MUSIC 模型接受任意快拍数，这里实例化时参数 T 可任意给定，实际由输入决定)
dam_model = DA_MUSIC(M=M, T=200, hidden_size=256, grid_size=grid_size, K_max=5).to(device)
dam_model.load_state_dict(torch.load('DA_MUSIC/checkpoints/da_music.pth', map_location=device))
dam_model.eval()

# ========== 信号生成函数 ==========
class SignalGenerator:
    def __init__(self, M=16, d=0.5):
        self.M = M
        self.d = d

    def generate(self, angles_deg, T, snr_db):
        """生成接收信号和协方差矩阵"""
        K = len(angles_deg)
        # 导向矢量矩阵 A (M, K)
        m_idx = np.arange(self.M)
        A = np.exp(-1j * 2 * np.pi * self.d * np.sin(np.deg2rad(angles_deg)) * m_idx[:, None])  # (M, K)

        # 信噪比线性值
        snr_linear = 10 ** (snr_db / 10)
        noise_power = 1.0 / snr_linear
        noise_std = np.sqrt(noise_power / 2)

        # 信号：独立复高斯，功率 1
        S = np.sqrt(0.5) * (np.random.randn(K, T) + 1j * np.random.randn(K, T))
        X_clean = A @ S  # (M, T)

        # 加性噪声
        N = noise_std * (np.random.randn(self.M, T) + 1j * np.random.randn(self.M, T))
        X_noisy = X_clean + N

        # 样本协方差矩阵，Frobenius 归一化
        R_hat = (X_noisy @ X_noisy.conj().T) / T
        norm = np.linalg.norm(R_hat, 'fro')
        R_hat_norm = R_hat / norm

        return X_noisy, R_hat_norm

gen = SignalGenerator(M, d)

# ========== MUSIC 算法（取谱前 K 个最高峰值） ==========
def music_topk(R, M, d, angle_grid, K):
    """返回 K 个估计角度（度）"""
    # 特征分解
    eigvals, eigvecs = np.linalg.eigh(R)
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

# ========== 主循环：遍历每一个快拍数 ==========
rmse_db = np.zeros(len(T_list))
rmse_cnn = np.zeros(len(T_list))
rmse_dam = np.zeros(len(T_list))
rmse_music = np.zeros(len(T_list))
rmse_esprit = np.zeros(len(T_list))

for idx_T, T in enumerate(T_list):
    print(f'正在处理快拍数 T = {T} ...')

    # 存储该快拍数下所有 MC 样本的预测
    db_preds = np.zeros((MC, K_true))
    cnn_preds = np.zeros((MC, K_true))
    dam_preds = np.zeros((MC, K_true))
    music_preds = np.zeros((MC, K_true))
    esprit_preds = np.zeros((MC, K_true))

    for mc in range(MC):
        # 生成一组样本
        X_noisy, R_norm = gen.generate(angles_true, T, SNR_dB)

        # ----- DB-JDOAnet -----
        # 输入: 2 通道 (实部, 虚部)
        X_db_input = np.stack([np.real(R_norm), np.imag(R_norm)], axis=0)  # (2, M, M)
        X_db_tensor = torch.from_numpy(X_db_input).float().unsqueeze(0).to(device)  # (1, 2, M, M)
        with torch.no_grad():
            doa_out_db, _, _ = db_model(X_db_tensor)  # (1, M)
        pred_db = doa_out_db.cpu().numpy().flatten()
        db_preds[mc] = np.sort(pred_db)[:K_true]  # 排序取前 K 个

        # ----- DeepCNN -----
        # 输入: 3 通道 (实部, 虚部, 相位)
        X_cnn_input = np.stack([np.real(R_norm), np.imag(R_norm), np.angle(R_norm)], axis=0)  # (3, M, M)
        X_cnn_tensor = torch.from_numpy(X_cnn_input).float().unsqueeze(0).to(device)
        with torch.no_grad():
            probs_cnn = cnn_model(X_cnn_tensor).cpu().numpy().flatten()  # (grid_size,)
        # 取概率最高的 K 个网格点
        topk_idx = np.argsort(probs_cnn)[-K_true:]
        pred_cnn = angle_grid[topk_idx]
        cnn_preds[mc] = np.sort(pred_cnn)

        # ----- DA-MUSIC -----
        # 输入: 时域信号 (2M, T)
        X_dam_input = np.concatenate([np.real(X_noisy), np.imag(X_noisy)], axis=0)  # (2M, T)
        X_dam_tensor = torch.from_numpy(X_dam_input).float().unsqueeze(0).to(device)
        with torch.no_grad():
            doa_out_dam, _, _ = dam_model(X_dam_tensor)  # (1, M-1)
        pred_dam = doa_out_dam.cpu().numpy().flatten()
        dam_preds[mc] = np.sort(pred_dam[:K_true])  # 取前 K 个并排序

        # ----- MUSIC -----
        music_preds[mc] = np.sort(music_topk(R_norm, M, d, angle_grid, K_true))

        # ----- ESPRIT -----
        esprit_preds[mc] = np.sort(esprit_doa(R_norm, M, d, K=K_true))

    # 计算各算法的 RMSE
    rmse_db[idx_T] = calc_rmse(db_preds, angles_true)
    rmse_cnn[idx_T] = calc_rmse(cnn_preds, angles_true)
    rmse_dam[idx_T] = calc_rmse(dam_preds, angles_true)
    rmse_music[idx_T] = calc_rmse(music_preds, angles_true)
    rmse_esprit[idx_T] = calc_rmse(esprit_preds, angles_true)

# ========== 绘图 ==========
plt.figure(figsize=(12, 8))
plt.loglog(T_list, rmse_db, 'o-', label='DB-JDOAnet',linewidth=2, markersize=8,clip_on=False)
plt.loglog(T_list, rmse_cnn, 's--', label='DeepCNN',linewidth=2, markersize=8,clip_on=False)
plt.loglog(T_list, rmse_dam, '^-.', label='DA-MUSIC',linewidth=2, markersize=8,clip_on=False)
plt.loglog(T_list, rmse_music, 'd:', label='MUSIC',linewidth=2, markersize=8,clip_on=False)
plt.loglog(T_list, rmse_esprit, 'v-', label='ESPRIT',linewidth=2, markersize=8,clip_on=False)
plt.xlabel('T(snapshots)')
plt.ylabel('RMSE(degrees)')
plt.xlim(20,2000)
plt.xticks(T_list, T_list)                     # 强制设置刻度和标签
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig('rmse_vs_snapshots.png', dpi=300)
plt.show()