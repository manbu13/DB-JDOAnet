"""
test4.py : 评估 DB-JDOAnet 和 DA-MUSIC 的信源数准确率随快拍数变化（K=1,3,5 同一张图）
条件：ULA M=16, d=λ/2, SNR=-5 dB, 信源数随机 {1,3,5}，每个 T 1000 组测试
快拍数 T = [20, 50, 100, 200, 500, 1000, 2000]
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

from DB_JDOAnet.net_structure import DBJDOAnet
from DA_MUSIC.net_structure_DA import DA_MUSIC

# ========== 参数设置 ==========
M = 16
d = 0.5
K_max = 5
SNR_dB = -5
T_list = [20, 50, 100, 200, 500, 1000, 2000]
MC = 1000

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ========== 加载模型 ==========
db_model = DBJDOAnet(M=M, K_max=K_max).to(device)
db_model.load_state_dict(torch.load('DB_JDOAnet/checkpoints/db_jdoanet.pth', map_location=device))
db_model.eval()

dam_model = DA_MUSIC(M=M, T=200, hidden_size=256, grid_size=121, K_max=K_max).to(device)
dam_model.load_state_dict(torch.load('DA_MUSIC/checkpoints/da_music.pth', map_location=device))
dam_model.eval()

# ========== 信号生成函数 ==========
def generate_sample(K, snr_db, T):
    angles = []
    while len(angles) < K:
        new_angle = np.random.uniform(-60, 60)
        if all(abs(new_angle - a) >= 3 for a in angles):
            angles.append(new_angle)
    angles = np.sort(angles)
    m_idx = np.arange(M)
    A = np.exp(-1j * 2 * np.pi * d * np.sin(np.deg2rad(angles)) * m_idx[:, None])
    S = np.sqrt(0.5) * (np.random.randn(K, T) + 1j * np.random.randn(K, T))
    X_clean = A @ S
    snr_linear = 10 ** (snr_db / 10)
    noise_power = 1.0 / snr_linear
    noise_std = np.sqrt(noise_power / 2)
    N = noise_std * (np.random.randn(M, T) + 1j * np.random.randn(M, T))
    X_noisy = X_clean + N
    R_hat = (X_noisy @ X_noisy.conj().T) / T
    norm = np.linalg.norm(R_hat, 'fro')
    R_norm = R_hat / norm
    return X_noisy, R_norm, angles, K

# ========== 评估循环 ==========
acc_db_by_K = {1: [], 3: [], 5: []}
acc_dam_by_K = {1: [], 3: [], 5: []}

for idx_T, T in enumerate(T_list):
    print(f'T = {T}')
    stats_db = {1: [0, 0], 3: [0, 0], 5: [0, 0]}
    stats_dam = {1: [0, 0], 3: [0, 0], 5: [0, 0]}

    for _ in range(MC):
        K = np.random.choice([1, 3, 5])
        X_noisy, R_norm, _, true_K = generate_sample(K, SNR_dB, T)

        # DB-JDOAnet
        X_db = np.stack([np.real(R_norm), np.imag(R_norm)], axis=0)
        X_db_t = torch.from_numpy(X_db).float().unsqueeze(0).to(device)
        with torch.no_grad():
            _, sn_logits_db, _ = db_model(X_db_t)
        pred_db = torch.argmax(sn_logits_db, dim=1).item() + 1

        # DA-MUSIC
        X_dam = np.concatenate([np.real(X_noisy), np.imag(X_noisy)], axis=0)
        X_dam_t = torch.from_numpy(X_dam).float().unsqueeze(0).to(device)
        with torch.no_grad():
            _, sn_logits_dam, _ = dam_model(X_dam_t)
        pred_dam = torch.argmax(sn_logits_dam, dim=1).item() + 1

        stats_db[true_K][1] += 1
        stats_dam[true_K][1] += 1
        if pred_db == true_K:
            stats_db[true_K][0] += 1
        if pred_dam == true_K:
            stats_dam[true_K][0] += 1

    for K_val in [1, 3, 5]:
        acc_db_by_K[K_val].append(stats_db[K_val][0] / stats_db[K_val][1] if stats_db[K_val][1] > 0 else 0.0)
        acc_dam_by_K[K_val].append(stats_dam[K_val][0] / stats_dam[K_val][1] if stats_dam[K_val][1] > 0 else 0.0)

# ========== 绘图（颜色区分 K，线型/标记区分模型） ==========
plt.figure(figsize=(12, 8))
colors = {1: 'tab:blue', 3: 'tab:red', 5: 'tab:green'}
for K_val in [1, 3, 5]:
    # DB-JDOAnet: 实线 + 圆圈
    plt.semilogx(T_list, np.array(acc_db_by_K[K_val]) * 100,
                 color=colors[K_val], linestyle='-', marker='o',
                 linewidth=2, markersize=8, label=f'DB-JDOAnet K={K_val}',clip_on=False)
    # DA-MUSIC: 虚线 + 十字
    plt.semilogx(T_list, np.array(acc_dam_by_K[K_val]) * 100,
                 color=colors[K_val], linestyle='--', marker='x',
                 linewidth=2, markersize=8, label=f'DA-MUSIC K={K_val}',clip_on=False)

plt.xlabel('Number of Snapshots (T)')
plt.xlim(20, 2000)
plt.xticks(T_list, T_list)
plt.ylabel('Accuracy (%)')
plt.grid(True, which='both', linestyle='--', alpha=0.7)
plt.legend()
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig('acc_vs_snapshots_per_K.png', dpi=300)
plt.show()