"""The 2D-to-3D lifting network.

A residual MLP in the style of Martinez et al., "A simple yet effective
baseline for 3d human pose estimation" (ICCV 2017). Small on purpose: it runs
once per camera frame in the browser through ONNX Runtime Web, alongside pose
estimation and physics, so a few megabytes and a couple of matrix multiplies
is the budget.
"""

from __future__ import annotations

import torch
from torch import nn

from pose.joints import NUM_JOINTS


class ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class LiftingNet(nn.Module):
    def __init__(self, width: int = 512, blocks: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(NUM_JOINTS * 2, width),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(blocks)])
        self.output = nn.Linear(width, NUM_JOINTS * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x)))

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
