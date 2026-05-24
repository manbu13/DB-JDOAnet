import torch.nn as nn

class BCEWithLogitsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()

    def forward(self, pred_probs, target_labels):
        # pred_probs: (B, grid_size), target_labels: (B, grid_size)
        return self.bce(pred_probs, target_labels)