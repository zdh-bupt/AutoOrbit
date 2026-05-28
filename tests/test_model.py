import importlib
import sys
import types
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


if torch is not None:
    class FakeTFNO1d(torch.nn.Module):
        def __init__(self, n_modes_height, in_channels, out_channels, hidden_channels, n_layers):
            super().__init__()
            self.projection = torch.nn.Conv1d(in_channels, out_channels, kernel_size=1)

        def forward(self, x):
            return self.projection(x)
else:
    FakeTFNO1d = None


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class ModelTests(unittest.TestCase):
    def setUp(self):
        self.original_neuralop = sys.modules.get("neuralop")
        fake_neuralop = types.SimpleNamespace(TFNO1d=FakeTFNO1d)
        sys.modules["neuralop"] = fake_neuralop

    def tearDown(self):
        if self.original_neuralop is None:
            sys.modules.pop("neuralop", None)
        else:
            sys.modules["neuralop"] = self.original_neuralop

    def test_build_model_returns_autoregressive_fno_with_expected_shape(self):
        fno = importlib.import_module("autoorbit.models.fno")

        model = fno.build_model(
            {
                "name": "FNO1d",
                "n_modes": 4,
                "in_channels": 6,
                "out_channels": 6,
                "hidden_channels": 8,
                "n_layers": 1,
                "input_length": 32,
                "output_length": 5,
                "enable_maneuver_correction": False,
            }
        )

        output = model(torch.randn(2, 6, 32))

        self.assertEqual(tuple(output.shape), (2, 6, 5))


if __name__ == "__main__":
    unittest.main()
