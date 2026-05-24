"""
损失函数：角度回归损失（匈牙利匹配）、信源数交叉熵损失、重建损失。
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import linear_sum_assignment


# def hungarian_loss(pred_angles, true_angles, K_list):
#     """
#     计算基于匈牙利匹配的角度均方误差。
#
#     输入:
#         pred_angles: Tensor, shape (B, M)     DOA分支原始输出（未排序）
#         true_angles: list of Tensors, 每个 shape (K_i,)  真实角度（升序）
#         K_list:      list of ints, 每个样本的真实信源数
#
#     返回:
#         loss: 标量 Tensor
#     """
#     B = pred_angles.size(0)
#     total_loss = 0.0
#     for i in range(B):
#         K = K_list[i]
#         if K == 0:
#             continue
#         sorted_pred, _ = torch.sort(pred_angles[i])    # (M,)
#         pred_K = sorted_pred[:K]                        # (K,)
#         true_K = true_angles[i]                         # (K,)
#
#         # 构造代价矩阵 (K, K)
#         cost_matrix = torch.zeros(K, K, device=pred_K.device)
#         for u in range(K):
#             for v in range(K):
#                 cost_matrix[u, v] = (pred_K[u] - true_K[v]) ** 2
#
#         cost_np = cost_matrix.detach().cpu().numpy()
#         row_ind, col_ind = linear_sum_assignment(cost_np)
#
#         # 计算匹配后MSE
#         matched_pred = pred_K[row_ind]
#         matched_true = true_K[col_ind]
#         mse = torch.mean((matched_pred - matched_true) ** 2)
#         total_loss += mse
#
#     return total_loss / B
def angle_loss(pred_angles, true_angles, K_list):
    """快速角度损失：直接排序后配对"""
    B = pred_angles.size(0)
    loss = 0.0
    for i in range(B):
        K = K_list[i]
        if K == 0: continue
        sorted_pred, _ = torch.sort(pred_angles[i])
        pred_K = sorted_pred[:K]
        true_K = true_angles[i]
        # 真实角度已升序（由 generate_angles 保证），因此直接配对
        mse = torch.mean((pred_K - true_K) ** 2)
        loss += mse
    return loss / B


class AngleLoss(nn.Module):
    """
    角度损失包装类。
    """
    def forward(self, pred_angles, true_angles, K_list):
        return angle_loss(pred_angles, true_angles, K_list)


class SourceNumberLoss(nn.Module):
    """
    信源数交叉熵损失。

    输入:
        logits : Tensor, shape (B, K_max)   模型输出的 logits
        targets: Tensor, shape (B,)          真实信源数 (值域 1..K_max)

    返回:
        loss: 标量 Tensor
    """
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        labels = targets - 1                  # 转为 0..K_max-1
        return self.ce(logits, labels)


def reconstruction_loss(denoised, clean):
    """
    自编码器重建损失（MSE）。

    输入:
        denoised: Tensor, shape (B, 2, M, M)  网络输出去噪结果
        clean:    Tensor, shape (B, 2, M, M)  干净协方差矩阵

    返回:
        loss: 标量 Tensor
    """
    return nn.functional.mse_loss(denoised, clean)