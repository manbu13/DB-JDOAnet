"""
损失函数：排列 RMSE 损失（用于 DOA）和交叉熵损失（用于信源数分类）。
"""

import torch
import torch.nn as nn
import numpy as np

class PermRMSE_Loss(nn.Module):
    """
    排列不变的 RMSE 损失：对预测角度和真实角度寻找最优匹配。
    输入:
        pred : (B, D_out) 预测角度（度），通常 D_out = M-1
        true_angles : list of tensors, 每个 tensor 形状 (K_i,)（度）
        K_list : list of ints, 真实信源数
    返回 标量损失
    """
    def forward(self, pred, true_angles, K_list):
        B = pred.size(0)
        loss = 0.0
        for i in range(B):
            K = K_list[i]
            if K == 0:
                continue
            # 取前 K 个预测
            pred_K = pred[i][:K]                            # (K,)
            true_K = true_angles[i]                         # (K,)
            # 寻找最小二乘误差的排列 (可参考匈牙利算法，这里使用穷举因为 K 很小)
            min_mse = float('inf')
            # 生成所有排列
            def permute(lst):
                if len(lst) == 0:
                    return [[]]
                perms = []
                for i in range(len(lst)):
                    for p in permute(lst[:i] + lst[i+1:]):
                        perms.append([lst[i]] + p)
                return perms

            # true_K 是 tensor，转为列表
            true_list = true_K.tolist()
            all_perms = permute(list(range(K)))
            for p_idx in all_perms:
                perm_true = true_K[torch.tensor(p_idx, device=true_K.device)]
                mse = torch.mean((pred_K - perm_true) ** 2)
                if mse < min_mse:
                    min_mse = mse
            loss += min_mse
        return loss / B


class CrossEntropyLoss(nn.Module):
    """交叉熵损失 (用于信源数分类)。"""
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        # targets: (B,) 取值 1..K_max，转换为 0..K_max-1
        labels = targets - 1
        return self.ce(logits, labels)