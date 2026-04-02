import torch.nn as nn

try:
    from app.services.lprnet_model import NUM_CLASSES
except ModuleNotFoundError:
    from backend.app.services.lprnet_model import NUM_CLASSES

INPUT_SIZE = 240   # smaller than 480 for speed


class RPNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Backbone: conv blocks downsample spatially, keep width > height
        self.features = nn.Sequential(
            # (3, 240, 240)
            nn.Conv2d(3, 64, 5, stride=2, padding=2),   # -> 120x120
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # -> 60x60
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, 3, stride=2, padding=1), # -> 30x30
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, stride=2, padding=1), # -> 15x15
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, stride=(2, 1), padding=1), # -> 8x15
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, stride=(2, 1), padding=1), # -> 4x15
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Collapse height, keep width as sequence length for CTC
        # After features: (B, 256, 4, 15)
        # Pool over height -> (B, 256, 1, 15) -> squeeze -> (B, 256, 15)
        self.classifier = nn.Sequential(
            nn.Conv2d(256, 512, (4, 1)),   # collapse H=4 -> 1
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv2d(512, NUM_CLASSES, 1),
        )

    def forward(self, x):
        # x: (B, 3, 240, 240)
        x = self.features(x)              # (B, 256, 4, 15)
        x = self.classifier(x)            # (B, NUM_CLASSES, 1, 15)
        x = x.squeeze(2)                  # (B, NUM_CLASSES, 15)
        return x                           # logits for CTC


def build_rpnet() -> RPNet:
    return RPNet()
