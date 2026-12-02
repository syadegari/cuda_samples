"""Keep the tutorial's complex FFT operations with real optimizer/DDP storage."""

import torch
from torch.nn.utils import parametrize

from upstream import tutorial


class ComplexView(torch.nn.Module):
    def forward(self, real_pair):
        return torch.view_as_complex(real_pair)


def distributed_fno(**kwargs):
    model = tutorial.FNO2d(**kwargs)
    for layer in model.spectral:
        for name in ("weight_low", "weight_high"):
            # The spectral layer receives the original dtype and shape;
            # collectives operate on float32 real/imaginary pairs.
            weight = getattr(layer, name).detach()
            setattr(layer, name, torch.nn.Parameter(torch.view_as_real(weight)))
            parametrize.register_parametrization(
                layer, name, ComplexView(), unsafe=True
            )
    return model
