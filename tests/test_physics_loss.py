import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


class PhysicsLossTests(unittest.TestCase):
    def test_build_physics_loss_returns_none_when_disabled(self):
        from autoorbit.losses.physics_informed import build_physics_loss

        self.assertIsNone(build_physics_loss({"physics_loss": {"physics_loss_weight": 0.0}}, [], "cpu"))

    @unittest.skipIf(torch is None, "torch is not installed in this environment")
    def test_placeholder_physics_loss_returns_skip_status(self):
        from autoorbit.losses.physics_informed import PhysicsLoss

        loss = PhysicsLoss()
        result = loss(
            torch.zeros(1, 2, 6),
            torch.zeros(1, 2, 6),
            torch.zeros(1, 2, dtype=torch.long),
            {},
        )

        self.assertEqual(result["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
