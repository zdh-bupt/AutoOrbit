try:
    import torch
except ModuleNotFoundError:
    torch = None


class PhysicsLoss:
    """Placeholder interface for the physics-informed residual loss.

    The uploaded project did not include the original HPOP/celestial-data
    implementation. This class keeps the training loop contract explicit while
    avoiding a misleading fake physics constraint.
    """

    def __init__(self, hpop_model=None, dataset=None, config=None):
        self.hpop_model = hpop_model
        self.dataset = dataset
        self.config = config or {}

    def __call__(self, predictions, reference_seq, time_indices, config=None):
        zero = predictions.new_tensor(0.0)
        return {
            "status": "skipped",
            "reason": "physics_model_not_configured",
            "total_physics_loss": zero,
            "physics_loss_x": zero,
            "physics_loss_y": zero,
            "physics_loss_z": zero,
            "n_samples": 0,
        }


class PrecomputedCelestialData:
    """Compatibility stub for older training code."""

    def __init__(self, datetime_objects, device, dtype=None):
        self.datetime_objects = list(datetime_objects)
        self.device = device
        self.dtype = dtype or (torch.float32 if torch is not None else None)


class HPOPModel:
    """Compatibility stub for older training code."""

    def __init__(self, device, celestial_data=None, dtype=None):
        self.device = device
        self.celestial_data = celestial_data
        self.dtype = dtype or (torch.float32 if torch is not None else None)


def build_physics_loss(config, datetime_objects, device, dataset=None):
    """Build the physics loss only when it is configured.

    Returns ``None`` when the loss weight is zero. Otherwise returns the
    placeholder interface above so the trainer can continue and report skipped
    physics samples until a real HPOP implementation is restored.
    """
    physics_config = config.get("physics_loss", {})
    if physics_config.get("physics_loss_weight", 0.0) <= 0:
        return None

    if torch is None:
        raise ModuleNotFoundError("torch is required to enable physics_loss")

    celestial_data = PrecomputedCelestialData(datetime_objects, device, dtype=torch.float32)
    hpop_model = HPOPModel(device, celestial_data, dtype=torch.float32)
    return PhysicsLoss(hpop_model, dataset, config)
