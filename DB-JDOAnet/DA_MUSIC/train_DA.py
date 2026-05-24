"""
联合训练函数：同时训练 DOA 回归和信源数分类器。
梯度隔离：分类器输入的特征值被 detach，因此分类损失不会干扰前端模块。
"""

import torch
from tqdm import tqdm
from loss_DA import PermRMSE_Loss, CrossEntropyLoss

def train_DA_MUSIC(model, train_loader, val_loader, epochs=100, lr=0.001, device='cuda'):
    """
    端到端联合训练 DA‑MUSIC。
    返回：train_loss_d_list, train_loss_c_list, val_loss_d_list, val_loss_c_list (各 epoch 的损失)
    """
    # 参数分组：w_d 训练除分类器外的所有模块；w_c 仅训练分类器
    w_d_params = []
    w_c_params = []
    for name, param in model.named_parameters():
        if 'sn_classifier' in name:
            w_c_params.append(param)
        else:
            w_d_params.append(param)

    optimizer_d = torch.optim.Adam(w_d_params, lr=lr)
    optimizer_c = torch.optim.Adam(w_c_params, lr=lr)

    criterion_d = PermRMSE_Loss()
    criterion_c = CrossEntropyLoss()

    # 记录每一 epoch 的损失
    train_loss_d_hist, train_loss_c_hist = [], []
    val_loss_d_hist, val_loss_c_hist = [], []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        running_loss_d, running_loss_c = 0.0, 0.0

        pbar = tqdm(train_loader, desc=f'DA-MUSIC Epoch {epoch+1}/{epochs}')
        for X_in, true_angles, K_list in pbar:
            X_in = X_in.to(device)
            true_angles_device = [a.to(device) for a in true_angles]
            K_tensor = torch.tensor(K_list, device=device, dtype=torch.long)

            # ---------- 前向传播 ----------
            doa_pred, sn_logits, _ = model(X_in)

            # ---------- 计算损失 ----------
            loss_d = criterion_d(doa_pred, true_angles_device, K_list)
            loss_c = criterion_c(sn_logits, K_tensor)

            # ---------- 反向传播 & 优化 ----------
            optimizer_d.zero_grad()
            loss_d.backward()
            optimizer_d.step()

            optimizer_c.zero_grad()
            loss_c.backward()
            optimizer_c.step()

            running_loss_d += loss_d.item()
            running_loss_c += loss_c.item()

            pbar.set_postfix({'loss_d': f'{loss_d.item():.4f}',
                              'loss_c': f'{loss_c.item():.4f}'})

        train_loss_d_hist.append(running_loss_d / len(train_loader))
        train_loss_c_hist.append(running_loss_c / len(train_loader))

        # 验证阶段
        model.eval()
        val_loss_d, val_loss_c = 0.0, 0.0
        with torch.no_grad():
            for X_in, true_angles, K_list in val_loader:
                X_in = X_in.to(device)
                true_angles_device = [a.to(device) for a in true_angles]
                K_tensor = torch.tensor(K_list, device=device, dtype=torch.long)

                doa_pred, sn_logits, _ = model(X_in)
                val_loss_d += criterion_d(doa_pred, true_angles_device, K_list).item()
                val_loss_c += criterion_c(sn_logits, K_tensor).item()

        val_loss_d_hist.append(val_loss_d / len(val_loader))
        val_loss_c_hist.append(val_loss_c / len(val_loader))

        print(f'Epoch {epoch+1}: Train D Loss = {train_loss_d_hist[-1]:.4f}, '
              f'Train C Loss = {train_loss_c_hist[-1]:.4f}, '
              f'Val D Loss = {val_loss_d_hist[-1]:.4f}, '
              f'Val C Loss = {val_loss_c_hist[-1]:.4f}')

    return (train_loss_d_hist, train_loss_c_hist,
            val_loss_d_hist, val_loss_c_hist)