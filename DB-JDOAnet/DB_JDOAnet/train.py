"""
两阶段训练函数。
"""

import torch
from tqdm import tqdm
from loss import AngleLoss, SourceNumberLoss, reconstruction_loss


def train_stage1(model, train_loader, val_loader, epochs=80, lr=1e-3, device='cuda'):
    """
    第一阶段：训练自编码器 + 特征提取器 + DOA分支。

    参数:
        model: DBJDOAnet 实例
        train_loader: 训练集 DataLoader
        val_loader:   验证集 DataLoader
        epochs, lr:   训练轮次与学习率
        device:       'cuda' 或 'cpu'

    返回:
        train_losses, val_losses: 各 epoch 损失列表
    """
    optimizer = torch.optim.Adam(
        list(model.autoencoder.parameters()) +
        list(model.feature_extractor.parameters()) +
        list(model.doa_branch.parameters()), lr=lr
    )
    angle_criterion = AngleLoss()
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Stage1 Epoch {epoch+1}/{epochs}')
        for X_in, X_clean, true_angles, true_K in pbar:
            X_in = X_in.to(device)
            X_clean = X_clean.to(device)
            true_angles_device = [a.to(device) for a in true_angles]

            optimizer.zero_grad()
            doa_out, _, denoised = model(X_in)
            loss_angle = angle_criterion(doa_out, true_angles_device, true_K)
            loss_recon = reconstruction_loss(denoised, X_clean)
            loss = loss_angle + 0.05 * loss_recon
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'batch_loss': f'{loss.item():.4f}'})

        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)

        # 验证
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for X_in, X_clean, true_angles, true_K in val_loader:
                X_in = X_in.to(device)
                X_clean = X_clean.to(device)
                true_angles_device = [a.to(device) for a in true_angles]
                doa_out, _, denoised = model(X_in)
                loss_angle = angle_criterion(doa_out, true_angles_device, true_K)
                loss_recon = reconstruction_loss(denoised, X_clean)
                val_total += (loss_angle + 0.05 * loss_recon).item()
        epoch_val_loss = val_total / len(val_loader)
        val_losses.append(epoch_val_loss)
        print(f'Stage1 Epoch {epoch+1}: Train Loss={epoch_train_loss:.4f}, Val Loss={epoch_val_loss:.4f}')

    return train_losses, val_losses


def train_stage2(model, train_loader, val_loader, epochs=20, lr=1e-4, device='cuda'):
    """
    第二阶段：冻结主干网络，仅训练信源数分支。

    返回:
        train_losses, val_losses
    """
    # 冻结除 sn_branch 外的所有参数
    for param in model.autoencoder.parameters():
        param.requires_grad = False
    for param in model.feature_extractor.parameters():
        param.requires_grad = False
    for param in model.doa_branch.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(model.sn_branch.parameters(), lr=lr)
    sn_criterion = SourceNumberLoss()
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()   # 仅 sn_branch 中的 dropout 生效
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Stage2 Epoch {epoch+1}/{epochs}')
        for X_in, _, _, true_K in pbar:
            X_in = X_in.to(device)
            # true_K 是 list of ints，转为 tensor
            true_K_tensor = torch.tensor(true_K, device=device, dtype=torch.long)

            optimizer.zero_grad()
            _, sn_logits, _ = model(X_in)
            loss = sn_criterion(sn_logits, true_K_tensor)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({'batch_loss': f'{loss.item():.4f}'})

        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)

        # 验证
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for X_in, _, _, true_K in val_loader:
                X_in = X_in.to(device)
                true_K_tensor = torch.tensor(true_K, device=device, dtype=torch.long)
                _, sn_logits, _ = model(X_in)
                loss = sn_criterion(sn_logits, true_K_tensor)
                val_total += loss.item()
        epoch_val_loss = val_total / len(val_loader)
        val_losses.append(epoch_val_loss)
        print(f'Stage2 Epoch {epoch+1}: Train Loss={epoch_train_loss:.4f}, Val Loss={epoch_val_loss:.4f}')

    return train_losses, val_losses