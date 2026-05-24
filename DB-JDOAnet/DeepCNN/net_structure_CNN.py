import torch.nn as nn

class DeepCNN(nn.Module):
    """
    输入: X : (B, 3, M, M)
    输出: prob : (B, grid_size) 每个网格点的概率
    """
    def __init__(self, M=16, grid_size=121):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=3, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.conv2 = self._conv_block(256, 256)
        self.conv3 = self._conv_block(256, 256)
        self.conv4 = self._conv_block(256, 256)

        # 经计算, M=16 时最终特征图尺寸 4x4
        fc_in = 256 * 4 * 4
        self.fc1 = nn.Sequential(
            nn.Linear(fc_in, 4096), nn.ReLU(inplace=True), nn.Dropout(0.3)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(4096, 2048), nn.ReLU(inplace=True), nn.Dropout(0.3)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(2048, 1024), nn.ReLU(inplace=True), nn.Dropout(0.3)
        )
        self.fc4 = nn.Sequential(
            nn.Linear(1024, grid_size), nn.Sigmoid()
        )

    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv1(x)   # (B,256,7,7)
        x = self.conv2(x)   # (B,256,6,6)
        x = self.conv3(x)   # (B,256,5,5)
        x = self.conv4(x)   # (B,256,4,4)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        return x