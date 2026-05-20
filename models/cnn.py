import torch
import torch.nn as nn
from typing import List


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

    def forward(self, x):
        return self.block(x)


class ModernCNN(nn.Module):
    def __init__(self, num_conv_blocks: int = 3, conv_channels_base: int = 64,
                 fc_hidden: int = 256, dropout: float = 0.3, num_classes: int = 10):
        super().__init__()

        channels = [3] + [min(conv_channels_base * (2 ** i), 512)
                          for i in range(num_conv_blocks)]

        self.features = nn.Sequential(
            *[ConvBlock(channels[i], channels[i + 1]) for i in range(num_conv_blocks)]
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 2))

        flat = channels[-1] * 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def create_cnn_from_config(config: dict, num_classes: int = 10) -> ModernCNN:
    return ModernCNN(
        num_conv_blocks=int(config["num_conv_blocks"]),
        conv_channels_base=int(config["conv_channels_base"]),
        fc_hidden=int(config["fc_hidden"]),
        dropout=float(config["dropout"]),
        num_classes=num_classes,
    )
