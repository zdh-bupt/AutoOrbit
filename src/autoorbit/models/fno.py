import torch
import torch.nn as nn
import neuralop

from autoorbit.maneuvers.correction import ManeuverCorrectionLayer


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
        encoded = self.input_encoder(x)
        adapted = self.adaptive_pool(encoded)
        decoded = self.output_decoder(adapted)

        if self.maneuver_correction is not None and maneuver_metadata is not None:
            decoded_sequence = decoded.permute(0, 2, 1)
            corrected = self.maneuver_correction(decoded_sequence, maneuver_metadata)
            return corrected.permute(0, 2, 1)

        return decoded


def build_model(config):
    """Build the configured orbit residual prediction model."""
    model_name = config.get("name", "FNO1d")
    if model_name != "FNO1d":
        raise ValueError(f"Unsupported model name: {model_name}")

    return AutoregressiveFNO1d(
        n_modes=config.get("n_modes", 8),
        in_channels=config.get("in_channels", 6),
        out_channels=config.get("out_channels", 6),
        hidden_channels=config.get("hidden_channels", 256),
        n_layers=config.get("n_layers", 4),
        input_length=config.get("input_length", 8640),
        output_length=config.get("output_length", 60),
        enable_maneuver_correction=config.get("enable_maneuver_correction", False),
        maneuver_config=config.get("maneuver_config"),
    )
