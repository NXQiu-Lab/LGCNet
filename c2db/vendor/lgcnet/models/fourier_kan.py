import math

import torch
import torch.nn as nn


class FourierKANLinear(nn.Module):
    """Fourier-series KAN layer used by the ehull element projector."""

    def __init__(self, in_features, out_features, harmonics=1, bias=True):
        super().__init__()
        if in_features <= 0 or out_features <= 0 or harmonics <= 0:
            raise ValueError("FourierKANLinear dimensions/harmonics must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.harmonics = int(harmonics)
        scale = 1.0 / math.sqrt(self.in_features * self.harmonics)
        self.fourier_coefficients = nn.Parameter(
            torch.randn(2, self.out_features, self.in_features, self.harmonics)
            * scale
        )
        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None

    def forward(self, values):
        original_shape = values.shape[:-1]
        values = values.reshape(-1, self.in_features)
        frequencies = torch.arange(
            1, self.harmonics + 1, device=values.device, dtype=values.dtype
        )
        phase = values.unsqueeze(-1) * frequencies
        output = torch.einsum(
            "bik,oik->bo", torch.cos(phase), self.fourier_coefficients[0]
        )
        output = output + torch.einsum(
            "bik,oik->bo", torch.sin(phase), self.fourier_coefficients[1]
        )
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*original_shape, self.out_features)


class FourierKANElementProjector(nn.Module):
    """Map per-element Formula Transformer context into atom updates."""

    def __init__(
        self, input_dim, output_dim, hidden_dim=96, harmonics=1, dropout=0.0
    ):
        super().__init__()
        if hidden_dim <= 0 or not 0.0 <= dropout < 1.0:
            raise ValueError("Invalid element-projector hidden_dim/dropout")
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            FourierKANLinear(input_dim, hidden_dim, harmonics=harmonics),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim, bias=False),
        )

    def forward(self, values):
        return self.network(values)
