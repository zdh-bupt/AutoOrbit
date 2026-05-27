from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from autoorbit.data.dataset import create_temporal_split_2024
from autoorbit.evaluation.inference import compute_metrics, load_model_checkpoint, run_prediction
from autoorbit.maneuvers.correction import ManeuverCorrectionLayer
from autoorbit.models.fno import build_model
from autoorbit.utils.config import load_config, resolve_project_path


def main(config_path=None, enable_correction=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(config_path)
    cfg["model"]["enable_maneuver_correction"] = False

    data_path = resolve_project_path(cfg["temporal_split"]["data_file"])
    _, _, test_dataset, _ = create_temporal_split_2024(
        data_path,
        cfg.get("preprocess"),
        cfg.get("dataset"),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=0,
    )

    model_instance = build_model(cfg.get("model"))
    checkpoint_path = resolve_project_path(cfg.get("checkpoint_dir", "checkpoints/autoregressive")) / "best_model.pt"
    model_instance, checkpoint = load_model_checkpoint(
        model_instance,
        checkpoint_path,
        device,
        return_checkpoint=True,
    )

    if enable_correction:
        scaler = checkpoint.get("scaler")
        if scaler is None:
            raise ValueError("Maneuver correction requires a scaler saved in the checkpoint.")
        maneuver_config = dict(cfg["model"].get("maneuver_config", {}))
        maneuver_config["unified_scaler"] = scaler
        if "res_data_file" in maneuver_config:
            maneuver_config["res_data_file"] = str(resolve_project_path(maneuver_config["res_data_file"]))
        if "man_data_file" in maneuver_config:
            maneuver_config["man_data_file"] = str(resolve_project_path(maneuver_config["man_data_file"]))
        model_instance.maneuver_correction = ManeuverCorrectionLayer(
            data_config=maneuver_config,
            enable_correction=True,
        )

    predictions, references = run_prediction(model_instance, test_loader, device)
    metrics = compute_metrics(predictions, references)

    summary_path = resolve_project_path("summary_results.csv")
    pd.DataFrame(
        {"metric": list(metrics.keys()), "value": list(metrics.values())}
    ).to_csv(summary_path, index=False)

    print("Test completed.")
    print(", ".join(f"{name}={value:.6f}" for name, value in metrics.items()))
    print(f"Results saved to: {summary_path}")


if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if arg != "--maneuver-correction"]
    path_arg = args[0] if args else None
    correction_arg = "--maneuver-correction" in sys.argv[1:]
    main(path_arg, enable_correction=correction_arg)
