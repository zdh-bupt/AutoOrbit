import numpy as np
import torch


def load_model_checkpoint(model, checkpoint_path, device, return_checkpoint=False):
    """Load model weights from a training checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        if "_metadata" in state_dict:
            state_dict = {k: v for k, v in state_dict.items() if k != "_metadata"}
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    if return_checkpoint:
        return model, checkpoint
    return model


def compute_metrics(predictions, references):
    """Compute summary regression metrics."""
    mse = ((predictions - references) ** 2).mean()
    return {"MSE": float(mse)}


def run_prediction(model, dataloader, device):
    """Run residual prediction for a full dataloader."""
    all_predictions = []
    all_references = []

    with torch.no_grad():
        for batch in dataloader:
            input_seq = batch["input_seq"].to(device)
            target_seq = batch["target_seq"].to(device)

            metadata = None
            if getattr(model, "maneuver_correction", None) is not None and batch.get("utc_times"):
                utc_times = batch["utc_times"]
                metadata = {
                    "start_time": utc_times[0][0] if isinstance(utc_times[0], (list, tuple)) else utc_times[0],
                    "time_step": 10,
                }

            output = model(input_seq.permute(0, 2, 1), maneuver_metadata=metadata)
            output = output.permute(0, 2, 1)

            all_predictions.append(output.cpu().numpy())
            all_references.append(target_seq[:, 1:, :].cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)
    references = np.concatenate(all_references, axis=0)
    return predictions, references
