from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class CallbackTests(unittest.TestCase):
    def test_lr_scheduler_steps_at_epoch_end(self):
        from autoorbit.training.callbacks import LRSchedulerCallback

        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.0))], lr=1.0)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.5)
        trainer = Mock(scheduler=scheduler)

        callback = LRSchedulerCallback()
        callback.set_trainer(trainer)
        callback.on_epoch_end(epoch=0, logs={})

        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.5)

    def test_epoch_model_saver_writes_checkpoint(self):
        from autoorbit.training.callbacks import EpochModelSaver

        with tempfile.TemporaryDirectory() as tmpdir:
            model = torch.nn.Linear(2, 1)
            trainer = Mock(
                model=model,
                optimizer=None,
                scheduler=None,
                config={"epochs": 1},
                global_batch_count=3,
            )

            callback = EpochModelSaver(directory=tmpdir, save_every_n_epochs=1)
            callback.set_trainer(trainer)
            callback.on_epoch_end(epoch=0, logs={"val_loss": 1.25})

            checkpoint_path = Path(tmpdir) / "epoch_001.pt"
            self.assertTrue(checkpoint_path.exists())


if __name__ == "__main__":
    unittest.main()
