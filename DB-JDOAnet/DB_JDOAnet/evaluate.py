"""
评估函数：计算角度 RMSE 和信源数准确率。
"""

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_rmse_and_accuracy(model, dataloader, device='cuda'):
    """
    在给定数据集上计算性能指标。

    参数:
        model: 训练好的 DBJDOAnet
        dataloader: 提供测试样本的 DataLoader
        device: 设备

    返回:
        rmse: 角度 RMSE (度)
        acc:  信源数准确率 (0~1)
    """
    model.eval()
    total_pair_errors = 0.0
    total_pairs = 0
    correct_sn = 0
    total_samples = 0

    with torch.no_grad():
        for X_in, _, true_angles, true_K in dataloader:
            X_in = X_in.to(device)
            doa_out, sn_logits, _ = model(X_in)                 # doa_out: (B, M)
            sn_probs = torch.softmax(sn_logits, dim=1)          # (B, K_max)
            pred_K = torch.argmax(sn_probs, dim=1) + 1         # 转为 1..K_max

            for i in range(X_in.size(0)):
                true_K_i = true_K[i]                            # int
                pred_K_i = pred_K[i].item()
                true_angles_i = true_angles[i].cpu().numpy()    # shape (K_i,)

                # --- 角度 RMSE 匹配 ---
                sorted_pred, _ = torch.sort(doa_out[i])
                pred_angles = sorted_pred[:pred_K_i].cpu().numpy()
                M_j = min(true_K_i, pred_K_i)
                if M_j > 0:
                    if true_K_i <= pred_K_i:
                        cost = np.zeros((true_K_i, pred_K_i))
                        for u in range(true_K_i):
                            for v in range(pred_K_i):
                                cost[u, v] = (true_angles_i[u] - pred_angles[v]) ** 2
                        row_ind, col_ind = linear_sum_assignment(cost)
                        errors = (true_angles_i[row_ind] - pred_angles[col_ind]) ** 2
                    else:
                        cost = np.zeros((pred_K_i, true_K_i))
                        for u in range(pred_K_i):
                            for v in range(true_K_i):
                                cost[u, v] = (pred_angles[u] - true_angles_i[v]) ** 2
                        row_ind, col_ind = linear_sum_assignment(cost)
                        errors = (pred_angles[row_ind] - true_angles_i[col_ind]) ** 2
                    total_pair_errors += np.sum(errors)
                    total_pairs += M_j

                # --- 信源数准确率 ---
                if pred_K_i == true_K_i:
                    correct_sn += 1
                total_samples += 1

    rmse = np.sqrt(total_pair_errors / total_pairs) if total_pairs > 0 else 0.0
    acc = correct_sn / total_samples if total_samples > 0 else 0.0
    return rmse, acc