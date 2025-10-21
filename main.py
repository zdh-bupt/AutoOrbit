import dataset
import preprocess
import trainer
import model
import yaml
from torch.utils.data import DataLoader
import torch
from callback import ProgressLogger, WandbCallback, ModelCheckpoint, LRSchedulerCallback, EpochModelSaver
from physics_loss import PrecomputedCelestialData, HPOPModel, PhysicsLoss
import wandb

wandb.login()


# main training entry for temporal split autoregressive setup
def main():
    with open("config.yaml", 'r') as f:
        cfg = yaml.safe_load(f)

    cfg['dataset']['target_size'] = 60
    cfg['dataset']['gap'] = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = "example.csv"
    train_dataset, val_dataset, test_dataset, scaler = dataset.create_temporal_split_2024(
        data_path, cfg.get("preprocess"), cfg.get("dataset")
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=True,
        num_workers=cfg.get("num_workers")
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=cfg.get("num_workers")
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=cfg.get("num_workers")
    )

    model_config = cfg.get("model").copy()
    model_instance = model.build_model(model_config)
    if model_instance is None:
        return

    all_datetime_objects = []
    if hasattr(train_dataset, 'datetime_objects'):
        all_datetime_objects.extend(train_dataset.datetime_objects)
    if hasattr(val_dataset, 'datetime_objects'):
        all_datetime_objects.extend(val_dataset.datetime_objects)
    if hasattr(test_dataset, 'datetime_objects'):
        all_datetime_objects.extend(test_dataset.datetime_objects)
    all_datetime_objects = sorted(list(set(all_datetime_objects)))

    celestial_data = PrecomputedCelestialData(all_datetime_objects, device, dtype=torch.float32)

    physics_loss_fn = None
    if cfg['physics_loss']['physics_loss_weight'] > 0:
        hpop_model = HPOPModel(device, celestial_data, dtype=torch.float32)
        physics_loss_fn = PhysicsLoss(hpop_model, train_dataset, cfg)

    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(
        model_instance.parameters(),
        lr=float(cfg.get("learning_rate"))
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        cfg.get("decay_factor")
    )
    epochs = cfg.get("epochs")

    class TrainingConfig:
        WANDB_PROJECT = "autoregressive-orbit-prediction"
        CHECKPOINT_DIR = "checkpoints/autoregressive"
        CHECKPOINT_FILENAME = "best_model.pt"
        EPOCH_SAVE_DIR = "checkpoints/autoregressive/epochs"

    callbacks = [
        ProgressLogger(),
        WandbCallback(
            project_name=TrainingConfig.WANDB_PROJECT,
            config=cfg,
            run_name="autoregressive_temporal_split_8640to60"
        ),
        ModelCheckpoint(
            directory=TrainingConfig.CHECKPOINT_DIR,
            filename=TrainingConfig.CHECKPOINT_FILENAME,
            monitor='val_loss',
            mode='min'
        ),
        EpochModelSaver(
            directory=TrainingConfig.EPOCH_SAVE_DIR,
            save_every_n_epochs=1
        ),
        LRSchedulerCallback()
    ]

    trainer_instance = trainer.Trainer(
        model_instance,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        scheduler,
        device,
        epochs,
        callbacks,
        physics_loss_fn=physics_loss_fn,
        config=cfg
    )

    try:
        trainer_instance.train()
    except KeyboardInterrupt:
        pass
    except Exception:
        pass
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# entry point
if __name__ == "__main__":
    main()
