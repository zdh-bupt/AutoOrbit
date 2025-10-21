import torch
import torch.nn as nn
import neuralop
from maneuver_correction import ManeuverCorrectionLayer


# autoregressive FNO1d with optional maneuver correction
class AutoregressiveFNO1d(nn.Module):
    def __init__(self, n_modes, in_channels, out_channels, hidden_channels, n_layers,
                 input_length=8640, output_length=60, enable_maneuver_correction=False,
                 maneuver_config=None):
        super().__init__()

        self.input_length = input_length
        self.output_length = output_length
        self.in_channels = in_channels
        self.out_channels = out_channels

        # encoder for the long input sequence
        self.input_encoder = neuralop.TFNO1d(
            n_modes_height=n_modes,
            in_channels=in_channels,
            out_channels=hidden_channels,
            hidden_channels=hidden_channels,
            n_layers=n_layers
        )

        # length adapter from input_length to output_length
        self.adaptive_pool = nn.AdaptiveAvgPool1d(output_length)

        # decoder for the short output sequence
        self.output_decoder = neuralop.TFNO1d(
            n_modes_height=min(n_modes, output_length // 2),
            in_channels=hidden_channels,
            out_channels=out_channels,
            hidden_channels=hidden_channels,
            n_layers=n_layers
        )

        # optional maneuver correction (inference only)
        if enable_maneuver_correction and maneuver_config:
            self.maneuver_correction = ManeuverCorrectionLayer(
                data_config=maneuver_config,
                enable_correction=True
            )
        else:
            self.maneuver_correction = None

    # forward pass with optional correction at inference
    def forward(self, x, maneuver_metadata=None):
        batch_size = x.shape[0]
        encoded = self.input_encoder(x)
        adapted = self.adaptive_pool(encoded)
        decoded = self.output_decoder(adapted)
