import torch
import numpy as np

def compute_rmse(model, dataloader, angle_grid, device='cuda'):
    """
    计算 DOA 估计的 RMSE（已知信源数 K）。
    angle_grid : 1D array, shape (grid_size,)
    """
    model.eval()
    total_sq_error = 0.0
    total_pairs = 0

    with torch.no_grad():
        for X_in, _, true_thetas, true_K in dataloader:
            X_in = X_in.to(device)
            outputs = model(X_in).cpu().numpy()
            for i in range(X_in.size(0)):
                K = true_K[i]
                prob = outputs[i]
                # 取概率最高的 K 个网格点
                top_k_idx = np.argsort(prob)[-K:]
                pred_angles = np.sort(angle_grid[top_k_idx])
                true_angles = np.sort(true_thetas[i].cpu().numpy())
                errors = (pred_angles - true_angles) ** 2
                total_sq_error += np.sum(errors)
                total_pairs += K

    return np.sqrt(total_sq_error / total_pairs) if total_pairs > 0 else 0.0