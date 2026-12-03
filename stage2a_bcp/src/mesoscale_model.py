"""Shared block encoder and ordered 128D diblock fusion."""
import torch
from torch import nn


class MesoscaleModel(nn.Module):
    def __init__(self, stage1, n_features, n_classes, frozen):
        super().__init__()
        self.stage1 = stage1
        self.frozen = frozen
        for parameter in self.stage1.parameters():
            parameter.requires_grad = False
        if not frozen:
            for parameter in self.stage1.encoder.layers[-1].parameters():
                parameter.requires_grad = True
            for parameter in self.stage1.norm.parameters():
                parameter.requires_grad = True
        d = stage1.norm.normalized_shape[0]
        self.fusion = nn.Sequential(nn.Linear(2 * d + n_features, 128), nn.ReLU(), nn.Dropout(.2),
                                    nn.Linear(128, 128), nn.ReLU(), nn.Dropout(.2))
        self.classifier = nn.Linear(128, n_classes)

    def encode_mesoscale(self, block_a, block_b, features):
        if self.frozen:
            self.stage1.eval()
            with torch.no_grad():
                z_a = self.stage1.encode(block_a)
                z_b = self.stage1.encode(block_b)
        else:
            z_a = self.stage1.encode(block_a)
            z_b = self.stage1.encode(block_b)
        return self.fusion(torch.cat([z_a, z_b, features], dim=1))

    def forward(self, block_a, block_b, features):
        return self.classifier(self.encode_mesoscale(block_a, block_b, features))
