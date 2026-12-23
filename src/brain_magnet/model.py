
from torch import nn


class CNN_STARR(nn.Module):
    """Original BRAIN-MAGNET CNN, compatible with pretrained checkpoints."""

    def __init__(self, seq_len=1000):
        super().__init__()
        if seq_len % 8:
            raise ValueError("Sequence length must be divisible by 8")

        self.model = nn.Sequential(
            nn.Conv2d(4, 128, (1, 11), padding="same"),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Conv2d(128, 256, (1, 9), padding="same"),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Conv2d(256, 512, (1, 7), padding="same"),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d((1, 2), (1, 2)),
            nn.Flatten(),
            nn.Linear(512 * (seq_len // 8), 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 1),
        )

    def forward(self, x):
        return self.model(x)
