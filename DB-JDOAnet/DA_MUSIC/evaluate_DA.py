"""
评估函数：计算角度 RMSE 和信源数准确率。
"""

import torch
import numpy as np

def compute_rmse_and_accuracy(model, dataloader, device='cuda'):
    """
    计算 DOA 估计的 RMSE (度) 和信源数准确率。
    模型返回 doa_pred (B, M-1) 和 sn_logits (B, K_max)。
    """
    model.eval()
    total_sq_error = 0.0
    total_pairs = 0
    correct_sn = 0
    total_samples = 0

    with torch.no_grad():
        for X_in, true_angles, K_list in dataloader:
            X_in = X_in.to(device)
            doa_pred, sn_logits, _ = model(X_in)
            # 信源数预测
            sn_pred = torch.argmax(sn_logits, dim=1) + 1   # 转为 1..K_max

            for i in range(X_in.size(0)):
                K_true = K_list[i]
                K_pred = sn_pred[i].item()
                pred_K = doa_pred[i][:K_pred].cpu().numpy() if K_pred > 0 else np.array([])
                true_K = true_angles[i].cpu().numpy()

                # 如果预测和真实数量不一致，截断或补零
                min_len = min(len(pred_K), len(true_K))
                if min_len > 0:
                    # 寻找最小误差排列 (计算 RMSE 时使用)
                    # 简单处理：排序后配对
                    pred_sorted = np.sort(pred_K)
                    true_sorted = np.sort(true_K)
                    # 如果数量不同，取较短者
                    if len(pred_sorted) > min_len:
                        pred_sorted = pred_sorted[:min_len]
                    if len(true_sorted) > min_len:
                        true_sorted = true_sorted[:min_len]
                    error = pred_sorted - true_sorted
                    total_sq_error += np.sum(error ** 2)
                    total_pairs += min_len

                # 信源数准确率
                if K_pred == K_true:
                    correct_sn += 1
                total_samples += 1

    rmse = np.sqrt(total_sq_error / total_pairs) if total_pairs > 0 else 0.0
    acc = correct_sn / total_samples if total_samples > 0 else 0.0
    return rmse, acc