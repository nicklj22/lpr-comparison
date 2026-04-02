import torch
import torch.nn as nn

# Indonesian plate characters: digits + uppercase letters
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BLANK = len(CHARS)          # CTC blank index
NUM_CLASSES = len(CHARS) + 1  # 37


def get_chars():
    return CHARS


class SmallBasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 4
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (1, 3), padding=(0, 1)),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LPRNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.5):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=1, padding=1),   # 94×24
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=1, padding=1),

            SmallBasicBlock(64, 128),
            nn.MaxPool2d(3, (1, 2), padding=1),          # 94×12 → 47×12 approx

            SmallBasicBlock(128, 256),
            SmallBasicBlock(256, 256),
            nn.MaxPool2d(3, (1, 2), padding=1),

            SmallBasicBlock(256, 512),
            nn.Dropout(dropout),
            nn.Conv2d(512, 512, (1, 4)),                 # collapse height
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(512, num_classes, (13, 1), padding=(6, 0)),
            nn.BatchNorm2d(num_classes),
            nn.ReLU(inplace=True),
        )

        # layer 2: 64ch, layer 6: 256ch, layer 13: 512ch, final: num_classes
        self.container = nn.Conv2d(
            64 + 256 + 512 + num_classes, num_classes, 1
        )

    def forward(self, x):
        # x: (B, 3, 24, 94)
        keep_features = []

        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i in (2, 6, 13):          # collect intermediate feature maps
                keep_features.append(x)

        # Final output width
        target_w = x.size(3)

        # Global average pool each kept feature over H, then interpolate to target_w
        global_context = []
        for f in keep_features:
            f = torch.mean(f, dim=2, keepdim=True)          # (B, C, 1, W')
            f = torch.nn.functional.interpolate(
                f, size=(1, target_w), mode="bilinear", align_corners=False
            )                                                # (B, C, 1, target_w)
            global_context.append(f)

        # Cat all + final x (avg over H to get 1×target_w)
        x_avg = torch.mean(x, dim=2, keepdim=True)          # (B, C, 1, target_w)
        global_context.append(x_avg)
        x = torch.cat(global_context, dim=1)                # (B, sum_C, 1, target_w)
        x = self.container(x)                               # (B, num_classes, 1, target_w)
        x = torch.squeeze(x, dim=2)                         # (B, num_classes, target_w)
        return x                                            # logits for CTC


def build_lprnet(dropout: float = 0.5) -> LPRNet:
    return LPRNet(num_classes=NUM_CLASSES, dropout=dropout)
