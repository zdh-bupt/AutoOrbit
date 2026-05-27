from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
from torch.utils.data import DataLoader

from autoorbit.data.dataset import create_temporal_split_2024
from autoorbit.losses.physics_informed import build_physics_loss
from autoorbit.models.fno import build_model
from autoorbit.training.callbacks import (
    EpochModelSaver,
    LRSchedulerCallback,
    ModelCheckpoint,
    ProgressLogger,
    WandbCallback,
)
from autoorbit.training.trainer import Trainer
from autoorbit.utils.config import load_config, resolve_project_path


def build_dataloaders(cfg):
    data_path = resolve_project_path(cfg["temporal_split"]["data_file"])
    train_dataset, val_dataset, test_dataset, scaler = create_temporal_split_2024(
        data_path,
        cfg.get("preprocess"),
        cfg.get("dataset"),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=True,
        num_workers=cfg.get("num_workers"),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=cfg.get("num_workers"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=cfg.get("num_workers"),
    )
    return train_loader, val_loader, test_loader, scaler


def main(config_path=None):
    cfg = load_config(config_path)
    cfg["dataset"]["target_size"] = cfg["model"].get("output_length", cfg["dataset"]["target_size"])
    cfg["dataset"]["gap"] = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, _ = build_dataloaders(cfg)

    model_config = dict(cfg.get("model"))
    maneuver_config = dict(model_config.get("maneuver_config", {}))
    if "res_data_file" in maneuver_config:
        maneuver_config["res_data_file"] = str(resolve_project_path(maneuver_config["res_data_file"]))
    if "man_data_file" in maneuver_config:
        maneuver_config["man_data_file"] = str(resolve_project_path(maneuver_config["man_data_file"]))
    model_config["maneuver_config"] = maneuver_config
    model_instance = build_model(model_config)

    all_datetime_objects = []
    for split_dataset in (train_loader.dataset, val_loader.dataset, test_loader.dataset):
        if hasattr(split_dataset, "datetime_objects"):
            all_datetime_objects.extend(split_dataset.datetime_objects)
    all_datetime_objects = sorted(set(all_datetime_objects))

    physics_loss_fn = build_physics_loss(
        cfg,
        all_datetime_objects,
        device,
        dataset=train_loader.dataset,
    )

    optimizer = torch.optim.Adam(
        model_instance.parameters(),
        lr=float(cfg.get("learning_rate")),
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        cfg.get("decay_factor"),
    )

    checkpoint_dir = resolve_project_path(cfg.get("checkpoint_dir", "checkpoints/autoregressive"))
    epoch_dir = checkpoint_dir / "epochs"
    wandb_enabled = bool(cfg.get("wandb", {}).get("enabled", False))

    callbacks = [
        ProgressLogger(),
        WandbCallback(
            project_name=cfg.get("wandb_project", "autoregressive-orbit-prediction"),
            config=cfg,
            run_name=cfg.get("run_name", "autoregressive_temporal_split_8640to60"),
            enabled=wandb_enabled,
        ),
        ModelCheckpoint(
            directory=str(checkpoint_dir),
            filename="best_model.pt",
            monitor="val_loss",
            mode="min",
        ),
        EpochModelSaver(
            directory=str(epoch_dir),
            save_every_n_epochs=1,
        ),
        LRSchedulerCallback(),
    ]

    trainer = Trainer(
        model_instance,
        train_loader,
        val_loader,
        torch.nn.MSELoss(),
        optimizer,
        scheduler,
        device,
        cfg.get("epochs"),
        callbacks,
        physics_loss_fn=physics_loss_fn,
        config=cfg,
    )
    trainer.train()


if __name__ == "__main__":
    path_arg = sys.argv[1] if len(sys.argv) > 1 else None
    main(path_arg)
