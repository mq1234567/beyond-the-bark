"""Our fine-tuned models, and how they are trained."""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models import Cnn14_8k      # PANN's own models.py, in the repo's pytorch folder

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints/Cnn14_8k_mAP=0.416.pth"

if torch.cuda.is_available():
    DEVICE = "cuda"     # NVIDIA GPU, e.g. Colab
elif torch.backends.mps.is_available():
    DEVICE = "mps"      # Mac GPU
else:
    DEVICE = "cpu"


class Block5Net(nn.Module):
    """PANN up to conv_block5, plus a small new head for the 3 situations."""

    def __init__(self, train_block5):
        super().__init__()

        # load the full pretrained PANN
        pann = Cnn14_8k(sample_rate=8000, window_size=256, hop_size=80,
                        mel_bins=64, fmin=50, fmax=4000, classes_num=527)
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        pann.load_state_dict(checkpoint["model"])

        # keep only the parts up to block 5
        self.spectrogram = pann.spectrogram_extractor
        self.logmel = pann.logmel_extractor
        self.bn0 = pann.bn0
        self.spec_augmenter = pann.spec_augmenter
        self.block1 = pann.conv_block1
        self.block2 = pann.conv_block2
        self.block3 = pann.conv_block3
        self.block4 = pann.conv_block4
        self.block5 = pann.conv_block5

        # freeze everything from PANN
        for p in self.parameters():
            p.requires_grad = False

        # optionally let block 5 learn
        if train_block5:
            for p in self.block5.parameters():
                p.requires_grad = True

        # new head: 2048 numbers -> 128 -> 3 situations
        self.head = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Dropout(0.5),
            nn.Linear(2048, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 3),
        )

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():          # keep PANN's normalisation statistics fixed
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):                 # x: (batch, samples)
        x = self.spectrogram(x)
        x = self.logmel(x)                # (batch, 1, time, 64)

        x = x.transpose(1, 3)             # bn0 expects the 64 mel bands in position 1
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)    # hide random strips

        x = self.block1(x, pool_size=(2, 2), pool_type="avg")
        x = self.block2(x, pool_size=(2, 2), pool_type="avg")
        x = self.block3(x, pool_size=(2, 2), pool_type="avg")
        x = self.block4(x, pool_size=(2, 2), pool_type="avg")
        x = self.block5(x, pool_size=(2, 2), pool_type="avg")   # (batch, 1024, time, frequency)

        x = x.mean(dim=3)                 # (batch, 1024, time)
        average = x.mean(dim=2)           # (batch, 1024)
        strongest = x.amax(dim=2)         # (batch, 1024)
        summary = torch.cat([average, strongest], dim=1)        # (batch, 2048)

        return self.head(summary)         # (batch, 3)


def train_model(net, clips, targets, train, epochs=15):
    """Train on the given rows and return the trained model."""
    net = net.to(DEVICE)
    train = torch.as_tensor(train)

    # new head: bigger steps. PANN's block 5 (if unfrozen): smaller steps
    parameter_groups = [{"params": net.head.parameters(), "lr": 1e-3}]
    block5_parameters = [p for p in net.block5.parameters() if p.requires_grad]
    if len(block5_parameters) > 0:
        parameter_groups.append({"params": block5_parameters, "lr": 1e-4})
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)

    # mistakes on rarer situations count more
    counts = torch.bincount(targets[train], minlength=3)
    class_weights = len(train) / (3 * counts)
    loss_func = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    for epoch in range(1, epochs + 1):
        net.train()
        shuffled_rows = train[torch.randperm(len(train))]
        losses = []

        for batch_rows in shuffled_rows.split(16):
            batch = clips[batch_rows].to(DEVICE)
            answers = targets[batch_rows].to(DEVICE)

            scores = net(batch)
            loss = loss_func(scores, answers)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if epoch % 5 == 0:
            print(f"  epoch {epoch}: loss {np.mean(losses):.3f}")

    return net
