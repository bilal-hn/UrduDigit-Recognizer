"""
cnn.py - a small Convolutional Neural Network for 64x64 digit images.

Architecture (input: 1 x 64 x 64 grayscale image):
  [Conv 3x3, 16 filters -> BatchNorm -> ReLU -> MaxPool 2x2]   -> 16 x 32 x 32
  [Conv 3x3, 32 filters -> BatchNorm -> ReLU -> MaxPool 2x2]   -> 32 x 16 x 16
  [Conv 3x3, 64 filters -> BatchNorm -> ReLU -> MaxPool 2x2]   -> 64 x 8 x 8
  Flatten                                                      -> 4096
  Linear 4096 -> 128 -> ReLU -> Dropout 0.4                    -> 128
  Linear 128 -> 11                                             -> 11 class scores
                                                (digits 0-9 + 10 = "not a digit")

The convolution layers find strokes and curves; the fully-connected layers
combine WHERE those strokes are into a digit decision. Softmax of the 11
scores gives the class probabilities that the certainty features (and
therefore the ANFIS) are built from.

(Kept small on purpose so it trains on a laptop CPU.)
"""
import torch.nn as nn


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class DigitCNN(nn.Module):
    def __init__(self, n_classes=11):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))   # raw scores (logits)
