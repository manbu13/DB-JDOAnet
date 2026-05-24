import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from signal_gen_CNN import DeepCNNDataset
from net_structure_CNN import DeepCNN
from train_CNN import train_deepcnn
from evaluate_CNN import compute_rmse


def collate_fn(batch):
    """
    自定义 collate：只堆叠张量部分，保持变长标签为 list。
    """
    X_in, labels, thetas, K = zip(*batch)
    X_in = torch.stack(X_in)
    labels = torch.stack(labels)
    return X_in, labels, list(thetas), list(K)


def plot_loss_curves(train_loss, val_loss):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_loss) + 1), train_loss, label='Train Loss')
    plt.plot(range(1, len(val_loss) + 1), val_loss, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('BCE Loss')
    plt.title('DeepCNN Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('deepcnn_loss_curve.png')
    plt.show()


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using {device}')

    M = 16
    grid_size = 121
    batch_size = 64
    checkpoint_path = 'checkpoints/deepcnn.pth'
    os.makedirs('checkpoints', exist_ok=True)

    angle_grid = np.linspace(-60, 60, grid_size)

    model = DeepCNN(M=M, grid_size=grid_size).to(device)

    # 检查已有模型
    if os.path.exists(checkpoint_path):
        choice = input("Found existing model. Retrain? (y/n): ")
        if choice.lower() != 'y':
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print("Loaded pretrained model.")
            val_dataset = DeepCNNDataset(M=M, K_list=[1, 2, 3], mode='val', val_size=15000)
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=4,        # ★ 多进程加载
                pin_memory=True,
                persistent_workers=False
            )
            rmse = compute_rmse(model, val_loader, angle_grid, device)
            print(f"Validation RMSE = {rmse:.4f}°")
            return

    # 创建数据集（与 DB‑JDOAnet 完全相同）
    print("Creating datasets (same as DB‑JDOAnet)...")
    train_dataset = DeepCNNDataset(M=M, K_list=[1, 2, 3], mode='train')
    val_dataset = DeepCNNDataset(M=M, K_list=[1, 2, 3], mode='val', val_size=15000)

    #
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,          # 根据 CPU 核心数调整
        pin_memory=True,
        persistent_workers=True  # 仅 PyTorch ≥ 1.7，保持 workers 常驻
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True,
        persistent_workers=False
    )

    print("Training DeepCNN for DOA estimation only...")
    train_loss, val_loss = train_deepcnn(
        model, train_loader, val_loader,
        epochs=100, lr=1e-5, device=device
    )

    torch.save(model.state_dict(), checkpoint_path)
    print(f"Model saved to {checkpoint_path}")

    plot_loss_curves(train_loss, val_loss)

    rmse = compute_rmse(model, val_loader, angle_grid, device)
    print(f"Final Validation RMSE = {rmse:.4f}°")


if __name__ == "__main__":
    main()