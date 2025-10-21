import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from dataset import create_temporal_split_2024
from model import build_model
import yaml
import os


# load model checkpoint
def load_model_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        if '_metadata' in state_dict:
            state_dict = {k: v for k, v in state_dict.items() if k != '_metadata'}
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# compute MSE metrics
def compute_metrics(predictions, references):
    mse = ((predictions - references) ** 2).mean()
    return float(mse)


# run model prediction for a full dataset
def run_prediction(model, dataloader, device):
    all_predictions = []
    all_references = []

    with torch.no_grad():
        for batch in dataloader:
            input_seq = batch['input_seq'].to(device)
            reference_seq = batch['reference_seq'].to(device)

            output = model(input_seq.permute(0, 2, 1))
            output = output.permute(0, 2, 1)

            all_predictions.append(output.cpu().numpy())
            all_references.append(reference_seq.cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)
    references = np.concatenate(all_references, axis=0)
    return predictions, references


# ask user to choose evaluation mode
def choose_mode():
    print("Select evaluation mode:")
    print("1 = standard prediction")
    print("2 = prediction with maneuver correction")
    mode = input("Enter 1 or 2: ").strip()
    if mode == "2":
        print("Mode selected: maneuver correction")
        return True
    print("Mode selected: standard")
    return False


# main testing entry
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open("config.yaml", 'r') as f:
        cfg = yaml.safe_load(f)

    enable_correction = choose_mode()
    cfg["model"]["enable_maneuver_correction"] = enable_correction

    data_path = "example.csv"
    _, _, test_dataset, _ = create_temporal_split_2024(
        data_path, cfg.get("preprocess"), cfg.get("dataset")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.get("batch_size"),
        shuffle=False,
        num_workers=0
    )

    model_instance = build_model(cfg.get("model"))
    model_instance = load_model_checkpoint(
        model_instance,
        "checkpoints/autoregressive/best_model.pt",
        device
    )

    predictions, references = run_prediction(model_instance, test_loader, device)
    mse = compute_metrics(predictions, references)

    summary_path = "summary_results.csv"
    pd.DataFrame({"metric": ["MSE"], "value": [mse]}).to_csv(summary_path, index=False)

    print("Test completed.")
    print(f"Evaluation metrics: MSE={mse:.6f}")
    print(f"Results saved to: {summary_path}")


# entry point
if __name__ == "__main__":
    main()
