import os
import torch
import wandb
import operator


# base class for all callbacks
class Callback:
    """Base callback interface."""

    def __init__(self):
        self.trainer = None

    def set_trainer(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, logs=None): pass
    def on_train_end(self, logs=None): pass
    def on_epoch_begin(self, epoch, logs=None): pass
    def on_epoch_end(self, epoch, logs=None): pass
    def on_batch_begin(self, batch, logs=None): pass
    def on_batch_end(self, batch, logs=None): pass
    def on_validation_end(self, logs=None): pass


# prints training progress per epoch
class ProgressLogger(Callback):
    """Log training progress at the end of each epoch."""

    def on_epoch_end(self, epoch, logs=None):
        train_loss = logs.get('train_epoch_loss', 'N/A')
        val_loss = logs.get('val_loss', 'N/A')
        train_physics_loss = logs.get('train_physics_loss', 0.0)
        lr = self.trainer.optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch + 1}/{self.trainer.epochs} | "
              f"Train Loss: {train_loss:.8f} | "
              f"Physics Loss: {train_physics_loss:.8f} | "
              f"Val Loss: {val_loss:.8f} | "
              f"LR: {lr:.2e}")


# logs metrics to Weights & Biases
class WandbCallback(Callback):
    """WandB logging callback."""

    def __init__(self, project_name, config, run_name=None, enabled=True):
        super().__init__()
        self.project_name = project_name
        self.config = config
        self.run_name = run_name
        self.enabled = enabled
        self.global_step = 0

    def on_train_begin(self, logs=None):
        if not self.enabled:
            return
        wandb.init(
            project=self.project_name,
            config=self.config,
            name=self.run_name
        )
        print("WandB initialized successfully")

    def on_batch_end(self, batch, logs=None):
        if not self.enabled:
            return
        self.global_step += 1

        if self.trainer.model.training and batch % 100 == 0:
            log_data = {
                "Train/BatchDataLoss": logs.get('loss', 0.0),
                "Train/BatchDataLossWeighted": logs.get('weighted_data_loss', 0.0),
                "Train/BatchTotalLoss": logs.get('total_loss', 0.0),
                "Train/LearningRate": self.trainer.optimizer.param_groups[0]['lr'],
                "Train/GlobalBatchCount": logs.get('global_batch_count', 0)
            }

            physics_loss = logs.get('physics_loss')
            if physics_loss is not None and physics_loss > 0:
                log_data.update({
                    "Train/BatchPhysicsLoss": physics_loss,
                    "Train/BatchPhysicsLossX": logs.get('physics_loss_x', 0.0),
                    "Train/BatchPhysicsLossY": logs.get('physics_loss_y', 0.0),
                    "Train/BatchPhysicsLossZ": logs.get('physics_loss_z', 0.0),
                    "Train/BatchPhysicsSamples": logs.get('physics_samples', 0),
                    "Train/PhysicsLossEnabled": 1.0
                })
            else:
                log_data["Train/PhysicsLossEnabled"] = 0.0

            try:
                wandb.log(log_data, step=self.global_step)
            except Exception as e:
                print(f"Warning: Failed to log to WandB: {e}")

    def on_epoch_end(self, epoch, logs=None):
        if not self.enabled:
            return
        log_data = {
            "Train/EpochDataLoss": logs.get('train_epoch_loss', 0.0),
            "Train/EpochDataLossWeighted": logs.get('train_epoch_loss', 0.0) * self.trainer.data_loss_weight,
            "Validation/Loss": logs.get('val_loss', 0.0),
            "Epoch": epoch + 1,
            "Train/LearningRate": self.trainer.optimizer.param_groups[0]['lr'],
            "Train/GlobalBatchCount": self.trainer.global_batch_count
        }

        train_physics_loss = logs.get('train_physics_loss', 0.0)
        physics_success_count = logs.get('train_physics_success_count', 0)
        physics_fail_count = logs.get('train_physics_fail_count', 0)

        if train_physics_loss > 0:
            log_data.update({
                "Train/EpochPhysicsLoss": train_physics_loss,
                "Train/EpochPhysicsLossWeighted": train_physics_loss * self.trainer.physics_loss_weight,
                "Train/EpochPhysicsLossX": logs.get('train_physics_loss_x', 0.0),
                "Train/EpochPhysicsLossY": logs.get('train_physics_loss_y', 0.0),
                "Train/EpochPhysicsLossZ": logs.get('train_physics_loss_z', 0.0),
                "Train/EpochPhysicsSamples": logs.get('train_physics_samples', 0.0),
                "Train/PhysicsSuccessCount": physics_success_count,
                "Train/PhysicsFailCount": physics_fail_count,
                "Train/PhysicsSuccessRate": physics_success_count / max(1, physics_success_count + physics_fail_count),
                "Train/EpochPhysicsEnabled": 1.0
            })
        else:
            log_data.update({
                "Train/EpochPhysicsEnabled": 0.0,
                "Train/PhysicsSuccessCount": physics_success_count,
                "Train/PhysicsFailCount": physics_fail_count
            })

        physics_start_batch = getattr(self.trainer, 'physics_loss_start_batch', 0)
        current_batch = getattr(self.trainer, 'global_batch_count', 0)

        log_data.update({
            "Train/PhysicsLossStartBatch": physics_start_batch,
            "Train/BatchesUntilPhysics": max(0, physics_start_batch - current_batch)
        })

        try:
            wandb.log(log_data, step=self.global_step)
        except Exception as e:
            print(f"Warning: Failed to log WandB epoch summary: {e}")

    def on_train_end(self, logs=None):
        if not self.enabled:
            return
        try:
            final_summary = {
                "Summary/TotalBatches": self.trainer.global_batch_count,
                "Summary/PhysicsLossStartBatch": getattr(self.trainer, 'physics_loss_start_batch', 0),
                "Summary/PhysicsLossEnabled": 1.0 if self.trainer.global_batch_count >
                                                   getattr(self.trainer, 'physics_loss_start_batch', 0) else 0.0
            }
            wandb.log(final_summary)
        except Exception as e:
            print(f"Warning: Failed to log WandB final summary: {e}")

        wandb.finish()
        print("WandB logging finished")


# save best model based on monitored metric
class ModelCheckpoint(Callback):
    """Save best model when validation metric improves."""

    def __init__(self, directory, filename, monitor='val_loss', mode='min'):
        super().__init__()
        self.directory = directory
        self.filename = filename
        self.monitor = monitor
        self.mode = mode
        self.compare_op = operator.lt if mode == 'min' else operator.gt
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        os.makedirs(self.directory, exist_ok=True)
        print(f"Checkpoint directory created: {self.directory}")

    def on_epoch_end(self, epoch, logs=None):
        current_value = logs.get(self.monitor)
        if current_value is None:
            return

        if self.compare_op(current_value, self.best_value):
            print(f"\n{self.monitor} improved: {self.best_value:.8f} → {current_value:.8f}")
            self.best_value = current_value
            filepath = os.path.join(self.directory, self.filename)
            scaler = self._get_scaler_from_dataset(self.trainer.train_loader.dataset)

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.trainer.model.state_dict(),
                'optimizer_state_dict': self.trainer.optimizer.state_dict(),
                'scheduler_state_dict': self.trainer.scheduler.state_dict() if self.trainer.scheduler else None,
                'best_value': self.best_value,
                'monitor': self.monitor,
                'config': self.trainer.config,
                'global_batch_count': getattr(self.trainer, 'global_batch_count', 0),
                'scaler': scaler
            }

            torch.save(checkpoint, filepath)
            print(f"Best model saved to: {filepath}")


    def _get_scaler_from_dataset(self, dataset):
        """Recursively retrieve scaler object from dataset."""
        try:
            if hasattr(dataset, 'get_scaler'):
                return dataset.get_scaler()
            elif hasattr(dataset, 'datasets') and len(dataset.datasets) > 0:
                return self._get_scaler_from_dataset(dataset.datasets[0])
            elif hasattr(dataset, 'dataset'):
                return self._get_scaler_from_dataset(dataset.dataset)
            else:
                print("Warning: failed to retrieve scaler, returning None")
                return None
        except Exception as e:
            print(f"Warning: error while getting scaler: {e}")
            return None


# step the configured PyTorch learning-rate scheduler after each epoch
class LRSchedulerCallback(Callback):
    """Advance the scheduler at epoch boundaries."""

    def on_epoch_end(self, epoch, logs=None):
        if self.trainer.scheduler is not None:
            self.trainer.scheduler.step()


# save periodic epoch checkpoints for reproducibility and restart
class EpochModelSaver(Callback):
    """Save model snapshots every N epochs."""

    def __init__(self, directory, save_every_n_epochs=1):
        super().__init__()
        self.directory = directory
        self.save_every_n_epochs = save_every_n_epochs
        os.makedirs(self.directory, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.save_every_n_epochs != 0:
            return

        filepath = os.path.join(self.directory, f"epoch_{epoch + 1:03d}.pt")
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.trainer.model.state_dict(),
            "optimizer_state_dict": self.trainer.optimizer.state_dict()
            if self.trainer.optimizer is not None else None,
            "scheduler_state_dict": self.trainer.scheduler.state_dict()
            if self.trainer.scheduler is not None else None,
            "config": self.trainer.config,
            "global_batch_count": getattr(self.trainer, "global_batch_count", 0),
            "logs": logs or {},
        }
        torch.save(checkpoint, filepath)
