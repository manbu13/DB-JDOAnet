"""
主程序：创建数据集、模型，两阶段训练，保存模型，绘制损失曲线。
"""

import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from signal_gen import DBJDOADataset
from net_structure import DBJDOAnet
from train import train_stage1, train_stage2
from evaluate import compute_rmse_and_accuracy


def collate_fn(batch):
    """
    自定义 collate 函数，处理变长角度标签。

    输入 batch: 列表，每个元素为 (X_in, X_clean, thetas, K)
    返回:
        X_in:    Tensor, (B, 2, M, M)
        X_clean: Tensor, (B, 2, M, M)
        thetas:  list of Tensors, 每个 shape (K_i,)
        K_list:  list of ints
    """
    X_in, X_clean, thetas, K = zip(*batch)
    X_in = torch.stack(X_in)
    X_clean = torch.stack(X_clean)
    return X_in, X_clean, list(thetas), list(K)


def plot_loss_curves(s1_train, s1_val, s2_train, s2_val):
    """绘制两个阶段的训练/验证损失曲线"""
    epochs1 = list(range(1, len(s1_train) + 1))
    epochs2 = list(range(len(s1_train) + 1, len(s1_train) + len(s2_train) + 1))
    plt.figure(figsize=(10, 5))
    plt.plot(epochs1, s1_train, label='Stage1 Train Loss')
    plt.plot(epochs1, s1_val, label='Stage1 Val Loss')
    plt.plot(epochs2, s2_train, label='Stage2 Train Loss')
    plt.plot(epochs2, s2_val, label='Stage2 Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')
    plt.show()


def main():
    # 1. 设备检测
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')

    # 2. 超参数
    M = 16
    K_max = 5
    batch_size = 64
    checkpoint_path = 'checkpoints/db_jdoanet.pth'
    os.makedirs('checkpoints', exist_ok=True)

    # 3. 创建模型
    model = DBJDOAnet(M=M, K_max=K_max).to(device)

    # 4. 检查已有模型
    if os.path.exists(checkpoint_path):
        choice = input("Found existing model. Retrain from scratch? (y/n): ")
        if choice.lower() != 'y':
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print("Loaded pretrained model.")
            # 简单评估验证集
            val_dataset = DBJDOADataset(M=M, mode='val', val_size=15000)
            val_loader = DataLoader(val_dataset, batch_size=batch_size,
                                    shuffle=False, collate_fn=collate_fn)
            rmse, acc = compute_rmse_and_accuracy(model, val_loader, device)
            print(f"Validation RMSE: {rmse:.4f}°, Accuracy: {acc:.2%}")
            return

    # 5. 准备数据集
    print("Creating datasets...")
    train_dataset = DBJDOADataset(M=M, mode='train')
    val_dataset = DBJDOADataset(M=M, mode='val', val_size=15000)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=4)

    # 6. 两阶段训练
    print("=== Stage 1 training (DOA) ===")
    s1_train, s1_val = train_stage1(model, train_loader, val_loader,
                                    epochs=160, lr=1e-2, device=device)

    print("\n=== Stage 2 training (Source Number) ===")
    s2_train, s2_val = train_stage2(model, train_loader, val_loader,
                                    epochs=40, lr=1e-3, device=device)

    # 保存模型
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Model saved to {checkpoint_path}")

    # 7. 绘制损失曲线
    plot_loss_curves(s1_train, s1_val, s2_train, s2_val)

    # 8. 最终评估
    val_rmse, val_acc = compute_rmse_and_accuracy(model, val_loader, device)
    print(f"Final Validation RMSE: {val_rmse:.4f}°, Accuracy: {val_acc:.2%}")


if __name__ == "__main__":
    main()