import numpy as np

def music_doa(R, M, d=0.5, angle_grid=np.linspace(-60, 60, 1201), K=None):
    """
    经典 MUSIC 算法估计 DOA。
    参数:
        R:  (M, M) 复数协方差矩阵
        M:  阵元数
        d:  阵元间距与波长比 (默认 0.5)
        angle_grid: 搜索网格 (度)
        K:  信源数
    返回:
        doa_estimates: 估计的 K 个 DOA (度, 升序)
    """
    if K is None:
        raise ValueError("K must be provided for MUSIC")

    # 特征分解 (升序特征值)
    eigvals, eigvecs = np.linalg.eigh(R)
    # 噪声子空间 (最小的 M-K 个特征向量)
    En = eigvecs[:, :M - K]

    # 计算 MUSIC 伪谱
    m_idx = np.arange(M)
    spectrum = np.zeros(len(angle_grid))
    for i, theta in enumerate(angle_grid):
        a = steering_vector(theta, M, d)
        spectrum[i] = 1.0 / np.real(a.conj().T @ En @ En.conj().T @ a)

    # 取最大的 K 个谱峰对应的角度 (避免 find_peaks 找不到峰)
    topk_idx = np.argpartition(spectrum, -K)[-K:]
    sorted_idx = topk_idx[np.argsort(spectrum[topk_idx])[::-1]]
    return np.sort(angle_grid[sorted_idx])


def steering_vector(theta_deg, M, d=0.5):
    """ULA 导向矢量 a(theta) = exp(-j*2π*d*m*sinθ)"""
    theta_rad = np.deg2rad(theta_deg)
    m = np.arange(M)
    return np.exp(-1j * 2 * np.pi * d * m * np.sin(theta_rad))


def esprit_doa(R, M, d=0.5, K=None):
    """
    TLS-ESPRIT 算法估计 DOA。
    参数:
        R:  (M, M) 复数协方差矩阵
        M:  阵元数
        d:  阵元间距与波长比 (默认 0.5)
        K:  信源数
    返回:
        doa_estimates: 估计的 K 个 DOA (度, 升序)
    """
    if K is None:
        raise ValueError("K must be specified for ESPRIT")

    # 特征分解 (eigh 给出升序)
    eigvals, eigvecs = np.linalg.eigh(R)
    # 信号子空间 (最大的 K 个特征向量)
    Es = eigvecs[:, M - K:]  # (M, K)

    # 两个子阵
    Es1 = Es[:-1, :]  # (M-1, K)
    Es2 = Es[1:, :]   # (M-1, K)

    # 构造 [Es1, Es2] 并进行 SVD
    combined = np.hstack([Es1, Es2])  # (M-1, 2K)
    _, _, Vh = np.linalg.svd(combined, full_matrices=False)
    # Vh 是右奇异向量的共轭转置，转置回来得到 V
    V = Vh.T.conj()  # (2K, 2K)

    # 将 V 等分为四个 K×K 块
    V11 = V[:K, :K]
    V12 = V[:K, K:]
    V21 = V[K:, :K]
    V22 = V[K:, K:]

    # TLS 解: Ψ = -V12 * inv(V22)  (使用伪逆提高稳定性)
    Psi = -V12 @ np.linalg.pinv(V22)

    # 对 Ψ 进行特征分解，获得相位因子
    phi = np.linalg.eigvals(Psi)

    # 角度计算: φ = -2π d sinθ  --> sinθ = -angle(φ) / (2π d)
    # 因为 d = 0.5, 2πd = π, 所以 sinθ = -angle(φ) / π
    angles_rad = np.arcsin(-np.angle(phi) / (2 * np.pi * d))
    doa_estimates = np.rad2deg(angles_rad)

    # 确保结果为实数且升序
    return np.sort(np.real(doa_estimates))