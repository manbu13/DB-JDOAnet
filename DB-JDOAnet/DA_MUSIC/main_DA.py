import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from signal_gen_DA import DA_MUSIC_Dataset
from net_structure_DA import DA_MUSIC
from train_DA import train_DA_MUSIC
from evaluate_DA import compute_rmse_and_accuracy


def collate_fn(batch):
    X_in, thetas, K = zip(*batch)
    X_in = torch.stack(X_in)
    return X_in, list(thetas), list(K)


def plot_loss_curves(train_d, train_c, val_d, val_c):
    epochs = range(1, len(train_d)+1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_d, label='Train D Loss')
    plt.plot(epochs, val_d, label='Val D Loss')
    plt.plot(epochs, train_c, label='Train C Loss')
    plt.plot(epochs, val_c, label='Val C Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('DA-MUSIC Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('da_music_loss.png')
    plt.show()


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using {device}')

    M = 16
    K_max = 5
    grid_size = 121
    batch_size = 64
    epochs = 200
    lr = 0.001
    checkpoint_path = 'checkpoints/da_music.pth'
    os.makedirs('checkpoints', exist_ok=True)

    model = DA_MUSIC(M=M, hidden_size=256, grid_size=grid_size, K_max=K_max).to(device)

    if os.path.exists(checkpoint_path):
        choice = input("Found existing model. Retrain? (y/n): ")
        if choice.lower() != 'y':
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            print("Loaded pretrained model.")
            val_dataset = DA_MUSIC_Dataset(M=M, mode='val', val_size=15000)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                    collate_fn=collate_fn, num_workers=4, pin_memory=True)
            rmse, acc = compute_rmse_and_accuracy(model, val_loader, device)
            print(f"Validation RMSE = {rmse:.4f}°, Accuracy = {acc:.2%}")
            return

    print("Creating datasets (same as DB‑JDOAnet)...")
    train_dataset = DA_MUSIC_Dataset(M=M, mode='train')
    val_dataset = DA_MUSIC_Dataset(M=M, mode='val', val_size=15000)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=4, pin_memory=True)

    print("Starting joint training (end‑to‑end with gradient isolation)...")
    train_d, train_c, val_d, val_c = train_DA_MUSIC(
        model, train_loader, val_loader, epochs=epochs, lr=lr, device=device
    )

    torch.save(model.state_dict(), checkpoint_path)
    print(f"Model saved to {checkpoint_path}")

    plot_loss_curves(train_d, train_c, val_d, val_c)

    val_rmse, val_acc = compute_rmse_and_accuracy(model, val_loader, device)
    print(f"Final Validation RMSE = {val_rmse:.4f}°, Accuracy = {val_acc:.2%}")


if __name__ == "__main__":
    main()