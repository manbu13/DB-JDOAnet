"""
test5.py : 在拉普拉斯白噪声和粉红噪声下，复现 test1 ~ test4 的全部评估。
噪声功率与高斯白噪声相同，其余设置 (角度、快拍数、SNR 等) 与对应 test 完全一致。
信源数准确率按 K=1,3,5 在同一张图中用不同颜色/线型展示。
共生成 8 张图片 (每种噪声下 4 张：RMSE vs SNR, RMSE vs snapshots, 准确率 vs SNR, 准确率 vs snapshots)
"""

import numpy as np
import matplotlib.pyplot as plt
import torch

# 模型导入
from DB_JDOAnet.net_structure import DBJDOAnet
from DeepCNN.net_structure_CNN import DeepCNN
from DA_MUSIC.net_structure_DA import DA_MUSIC
from classic_method import esprit_doa

# ===================== 基本参数 =====================
M = 16
d = 0.5
K_max = 5
grid_size = 121
angle_grid = np.linspace(-60, 60, grid_size)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ===================== 加载模型 =====================
db_model = DBJDOAnet(M=M, K_max=K_max).to(device)
db_model.load_state_dict(torch.load('DB_JDOAnet/checkpoints/db_jdoanet.pth', map_location=device))
db_model.eval()

cnn_model = DeepCNN(M=M, grid_size=grid_size).to(device)
cnn_model.load_state_dict(torch.load('DeepCNN/checkpoints/deepcnn.pth', map_location=device))
cnn_model.eval()

dam_model = DA_MUSIC(M=M, T=200, hidden_size=256, grid_size=grid_size, K_max=K_max).to(device)
dam_model.load_state_dict(torch.load('DA_MUSIC/checkpoints/da_music.pth', map_location=device))
dam_model.eval()


# ===================== 噪声生成 =====================
def generate_noise(noise_type, M, T, noise_power):
    if noise_type == 'laplace':
        b = np.sqrt(noise_power / 4)
        real = np.random.laplace(0, b, (M, T))
        imag = np.random.laplace(0, b, (M, T))
        return real + 1j * imag
    elif noise_type == 'pink':
        noise = np.zeros((M, T), dtype=np.complex64)
        for m in range(M):
            white = np.random.randn(T) + 1j * np.random.randn(T)
            fft = np.fft.rfft(white)
            freqs = np.fft.rfftfreq(T, d=1.0)
            freqs[0] = freqs[1] if len(freqs) > 1 else 1e-10
            fft_filtered = fft / np.sqrt(freqs)
            pink = np.fft.irfft(fft_filtered, n=T)
            pink = pink / np.std(pink) * np.sqrt(noise_power / 2)
            noise[m] = pink
        return noise
    else:
        raise ValueError("Unknown noise type")


# ===================== 信号生成 =====================
def generate_sample(K, snr_db, T, noise_type, fixed_angles=None):
    if fixed_angles is not None:
        angles = fixed_angles
        K = len(angles)
    else:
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
    N = generate_noise(noise_type, M, T, noise_power)
    X_noisy = X_clean + N
    R_hat = (X_noisy @ X_noisy.conj().T) / T
    norm = np.linalg.norm(R_hat, 'fro')
    R_norm = R_hat / norm
    return X_noisy, R_norm, angles, K


# ===================== 算法预测接口 =====================
def music_topk(R, K):
    _, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, :M - K]
    m_idx = np.arange(M)
    spectrum = np.zeros(len(angle_grid))
    for i, theta in enumerate(angle_grid):
        a = np.exp(-1j * 2 * np.pi * d * np.sin(np.deg2rad(theta)) * m_idx)
        spectrum[i] = 1.0 / np.real(a.conj().T @ En @ En.conj().T @ a)
    topk_idx = np.argpartition(spectrum, -K)[-K:]
    sorted_idx = topk_idx[np.argsort(spectrum[topk_idx])[::-1]]
    return angle_grid[sorted_idx]

def predict_db(R_norm):
    X_db = np.stack([np.real(R_norm), np.imag(R_norm)], axis=0)
    X_t = torch.from_numpy(X_db).float().unsqueeze(0).to(device)
    with torch.no_grad():
        doa, sn_logits, _ = db_model(X_t)
    return doa.cpu().numpy().flatten(), sn_logits.cpu().numpy().flatten()

def predict_cnn(R_norm):
    X_cnn = np.stack([np.real(R_norm), np.imag(R_norm), np.angle(R_norm)], axis=0)
    X_t = torch.from_numpy(X_cnn).float().unsqueeze(0).to(device)
    with torch.no_grad():
        probs = cnn_model(X_t).cpu().numpy().flatten()
    return probs

def predict_dam(X_noisy):
    X_dam = np.concatenate([np.real(X_noisy), np.imag(X_noisy)], axis=0)
    X_t = torch.from_numpy(X_dam).float().unsqueeze(0).to(device)
    with torch.no_grad():
        doa, sn_logits, _ = dam_model(X_t)
    return doa.cpu().numpy().flatten(), sn_logits.cpu().numpy().flatten()

def calc_rmse_from_preds(preds_batch, true_angles):
    errors = np.sort(preds_batch, axis=1) - np.sort(true_angles)
    mse = np.mean(np.sum(errors ** 2, axis=1)) / len(true_angles)
    return np.sqrt(mse)


# ===================== 各测试场景 =====================

# 1. RMSE vs SNR (test1样式)
def run_rmse_vs_snr(noise_type):
    snr_range = np.arange(-15, 6)
    T = 100
    MC = 1000
    angles_test = np.array([-10.4, 10.4, -20.5])
    K = 3

    rmse_db = np.zeros(len(snr_range))
    rmse_cnn = np.zeros(len(snr_range))
    rmse_dam = np.zeros(len(snr_range))
    rmse_music = np.zeros(len(snr_range))
    rmse_esprit = np.zeros(len(snr_range))

    for i, snr in enumerate(snr_range):
        db_preds = np.zeros((MC, K))
        cnn_preds = np.zeros((MC, K))
        dam_preds = np.zeros((MC, K))
        music_preds = np.zeros((MC, K))
        esprit_preds = np.zeros((MC, K))
        for mc in range(MC):
            X_noisy, R_norm, _, _ = generate_sample(K, snr, T, noise_type, fixed_angles=angles_test)
            doa_db, _ = predict_db(R_norm)
            db_preds[mc] = np.sort(doa_db)[:K]
            probs = predict_cnn(R_norm)
            topk = np.argsort(probs)[-K:]
            cnn_preds[mc] = np.sort(angle_grid[topk])
            doa_dam, _ = predict_dam(X_noisy)
            dam_preds[mc] = np.sort(doa_dam[:K])
            music_preds[mc] = np.sort(music_topk(R_norm, K))
            esprit_preds[mc] = np.sort(esprit_doa(R_norm, M, d, K=K))
        rmse_db[i] = calc_rmse_from_preds(db_preds, angles_test)
        rmse_cnn[i] = calc_rmse_from_preds(cnn_preds, angles_test)
        rmse_dam[i] = calc_rmse_from_preds(dam_preds, angles_test)
        rmse_music[i] = calc_rmse_from_preds(music_preds, angles_test)
        rmse_esprit[i] = calc_rmse_from_preds(esprit_preds, angles_test)

    plt.figure(figsize=(12, 8))
    plt.semilogy(snr_range, rmse_db, 'o-', label='DB-JDOAnet', linewidth=2, markersize=8, clip_on=False)
    plt.semilogy(snr_range, rmse_cnn, 's--', label='DeepCNN', linewidth=2, markersize=8, clip_on=False)
    plt.semilogy(snr_range, rmse_dam, '^-.', label='DA-MUSIC', linewidth=2, markersize=8, clip_on=False)
    plt.semilogy(snr_range, rmse_music, 'd:', label='MUSIC', linewidth=2, markersize=8, clip_on=False)
    plt.semilogy(snr_range, rmse_esprit, 'v-', label='ESPRIT', linewidth=2, markersize=8, clip_on=False)
    plt.xlabel('SNR(dB)')
    plt.ylabel('RMSE(degrees)')
    plt.xlim(-15, 5)
    plt.xticks(np.arange(-15, 6, 1))
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(f'rmse_vs_snr_{noise_type}.png', dpi=300)
    plt.show()


# 2. RMSE vs Snapshots (test2样式)
def run_rmse_vs_snapshots(noise_type):
    T_list = [20, 50, 100, 200, 500, 1000, 2000]
    snr = -5
    MC = 1000
    angles_test = np.array([-10.4, 10.4, -20.5])
    K = 3

    rmse_db = np.zeros(len(T_list))
    rmse_cnn = np.zeros(len(T_list))
    rmse_dam = np.zeros(len(T_list))
    rmse_music = np.zeros(len(T_list))
    rmse_esprit = np.zeros(len(T_list))

    for i, T in enumerate(T_list):
        db_preds = np.zeros((MC, K))
        cnn_preds = np.zeros((MC, K))
        dam_preds = np.zeros((MC, K))
        music_preds = np.zeros((MC, K))
        esprit_preds = np.zeros((MC, K))
        for mc in range(MC):
            X_noisy, R_norm, _, _ = generate_sample(K, snr, T, noise_type, fixed_angles=angles_test)
            doa_db, _ = predict_db(R_norm)
            db_preds[mc] = np.sort(doa_db)[:K]
            probs = predict_cnn(R_norm)
            topk = np.argsort(probs)[-K:]
            cnn_preds[mc] = np.sort(angle_grid[topk])
            doa_dam, _ = predict_dam(X_noisy)
            dam_preds[mc] = np.sort(doa_dam[:K])
            music_preds[mc] = np.sort(music_topk(R_norm, K))
            esprit_preds[mc] = np.sort(esprit_doa(R_norm, M, d, K=K))
        rmse_db[i] = calc_rmse_from_preds(db_preds, angles_test)
        rmse_cnn[i] = calc_rmse_from_preds(cnn_preds, angles_test)
        rmse_dam[i] = calc_rmse_from_preds(dam_preds, angles_test)
        rmse_music[i] = calc_rmse_from_preds(music_preds, angles_test)
        rmse_esprit[i] = calc_rmse_from_preds(esprit_preds, angles_test)

    plt.figure(figsize=(10, 6))
    plt.loglog(T_list, rmse_db, 'o-', label='DB-JDOAnet', linewidth=2, markersize=8, clip_on=False)
    plt.loglog(T_list, rmse_cnn, 's--', label='DeepCNN', linewidth=2, markersize=8, clip_on=False)
    plt.loglog(T_list, rmse_dam, '^-.', label='DA-MUSIC', linewidth=2, markersize=8, clip_on=False)
    plt.loglog(T_list, rmse_music, 'd:', label='MUSIC', linewidth=2, markersize=8, clip_on=False)
    plt.loglog(T_list, rmse_esprit, 'v-', label='ESPRIT', linewidth=2, markersize=8, clip_on=False)
    plt.xlabel('T(snapshots)')
    plt.ylabel('RMSE(degrees)')
    plt.xlim(20, 2000)
    plt.xticks(T_list, T_list)
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.legend()
    plt.savefig(f'rmse_vs_snapshots_{noise_type}.png', dpi=300)
    plt.show()


# 3. 信源数准确率 vs SNR (单图，K=1,3,5 曲线合并)
def run_acc_vs_snr(noise_type):
    snr_range = np.arange(-15, 6)
    T = 1000
    MC = 1000
    K_list = [1, 3, 5]

    acc_db_by_K = {1: [], 3: [], 5: []}
    acc_dam_by_K = {1: [], 3: [], 5: []}

    for i, snr in enumerate(snr_range):
        print(f'  Acc vs SNR: noise={noise_type}, snr={snr} dB')
        stats_db = {1: [0, 0], 3: [0, 0], 5: [0, 0]}
        stats_dam = {1: [0, 0], 3: [0, 0], 5: [0, 0]}

        for _ in range(MC):
            K = np.random.choice(K_list)
            X_noisy, R_norm, _, K_true = generate_sample(K, snr, T, noise_type)
            _, sn_db = predict_db(R_norm)
            pred_db = np.argmax(sn_db) + 1
            _, sn_dam = predict_dam(X_noisy)
            pred_dam = np.argmax(sn_dam) + 1

            stats_db[K_true][1] += 1
            stats_dam[K_true][1] += 1
            if pred_db == K_true:
                stats_db[K_true][0] += 1
            if pred_dam == K_true:
                stats_dam[K_true][0] += 1

        for k in K_list:
            acc_db_by_K[k].append(stats_db[k][0] / stats_db[k][1] if stats_db[k][1] > 0 else 0.0)
            acc_dam_by_K[k].append(stats_dam[k][0] / stats_dam[k][1] if stats_dam[k][1] > 0 else 0.0)

    # 绘图：一张图包含所有曲线
    plt.figure(figsize=(12, 8))
    colors = {1: 'tab:blue', 3: 'tab:red', 5: 'tab:green'}
    for K_val in [1, 3, 5]:
        # DB-JDOAnet: 实线 + 圆圈
        plt.plot(snr_range, np.array(acc_db_by_K[K_val]) * 100,
                 color=colors[K_val], linestyle='-', marker='o',
                 linewidth=2, markersize=8, label=f'DB-JDOAnet K={K_val}',clip_on=False)
        # DA-MUSIC: 虚线 + 十字
        plt.plot(snr_range, np.array(acc_dam_by_K[K_val]) * 100,
                 color=colors[K_val], linestyle='--', marker='x',
                 linewidth=2, markersize=8, label=f'DA-MUSIC K={K_val}',clip_on=False)

    plt.xlabel('SNR (dB)')
    plt.xlim(-15, 5)
    plt.xticks(np.arange(-15, 6, 1))
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    plt.legend()
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(f'acc_vs_snr_{noise_type}.png', dpi=300)
    plt.show()


# 4. 信源数准确率 vs 快拍数 (单图，K=1,3,5 曲线合并)
def run_acc_vs_snapshots(noise_type):
    T_list = [20, 50, 100, 200, 500, 1000, 2000]
    snr = -5
    MC = 1000
    K_list = [1, 3, 5]

    acc_db_by_K = {1: [], 3: [], 5: []}
    acc_dam_by_K = {1: [], 3: [], 5: []}

    for T in T_list:
        print(f'  Acc vs Snapshots: noise={noise_type}, T={T}')
        stats_db = {1: [0, 0], 3: [0, 0], 5: [0, 0]}
        stats_dam = {1: [0, 0], 3: [0, 0], 5: [0, 0]}

        for _ in range(MC):
            K = np.random.choice(K_list)
            X_noisy, R_norm, _, K_true = generate_sample(K, snr, T, noise_type)
            _, sn_db = predict_db(R_norm)
            pred_db = np.argmax(sn_db) + 1
            _, sn_dam = predict_dam(X_noisy)
            pred_dam = np.argmax(sn_dam) + 1

            stats_db[K_true][1] += 1
            stats_dam[K_true][1] += 1
            if pred_db == K_true:
                stats_db[K_true][0] += 1
            if pred_dam == K_true:
                stats_dam[K_true][0] += 1

        for k in K_list:
            acc_db_by_K[k].append(stats_db[k][0] / stats_db[k][1] if stats_db[k][1] > 0 else 0.0)
            acc_dam_by_K[k].append(stats_dam[k][0] / stats_dam[k][1] if stats_dam[k][1] > 0 else 0.0)

    # 绘图：一张图包含所有曲线
    plt.figure(figsize=(12, 8))
    colors = {1: 'tab:blue', 3: 'tab:red', 5: 'tab:green'}
    for K_val in [1, 3, 5]:
        plt.semilogx(T_list, np.array(acc_db_by_K[K_val]) * 100,
                     color=colors[K_val], linestyle='-', marker='o',
                     linewidth=2, markersize=8, label=f'DB-JDOAnet K={K_val}',clip_on=False)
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
    plt.savefig(f'acc_vs_snapshots_{noise_type}.png', dpi=300)
    plt.show()


# ===================== 主函数 =====================
if __name__ == "__main__":
    for noise in ['laplace', 'pink']:
        print(f"Evaluating under {noise} noise...")
        run_rmse_vs_snr(noise)
        run_rmse_vs_snapshots(noise)
        run_acc_vs_snr(noise)
        run_acc_vs_snapshots(noise)