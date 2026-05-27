# AutoOrbit: Physics-Informed Satellite Orbit Prediction

This is the official implementation of the a KDD 2026 paper, *"AutoOrbit: Physics-Informed Satellite Orbit Prediction"*.

## Overview

Accurate onboard orbit prediction is essential for autonomous satellite operations. Existing
methods fall into two categories — physics-based and data-driven — but both face critical
limitations under realistic onboard conditions. Physics-based methods degrade significantly
due to noisy input data and the lack of real-time model parameter updates, while data-driven
methods often violate fundamental physical laws, producing physically inconsistent trajectories.
Moreover, both approaches suffer severe performance degradation during maneuvers.

**AutoOrbit** addresses these challenges through a hierarchical decomposition of orbital
behavior that enforces physical consistency across three levels:

| Level | Component | Description |
| --- | --- | --- |
| Global | Reference Orbit Reconstruction | Prevents long-horizon drift by anchoring predictions to a stable reference. |
| Local | Physics-Informed Fourier Neural Operator | Learns fine-grained residual dynamics constrained by physical laws. |
| Discrete | Maneuver-Aware Variational Correction | Ensures trajectory continuity across scheduled maneuvers via six-element correction. |

Experimental results on three operational in-orbit satellites demonstrate **62.71 m** position
error at a 30-minute prediction horizon — over **60% improvement** over baseline methods.
Deployment profiling on a flight-representative Jetson Orin Nano shows efficient resource
utilization with stable power and thermal behavior.

## Architecture

<!-- TODO: add architecture figure -->
<!-- <div align="center"> -->
<!-- <img src="assets/architecture.png" width="1400"> -->
<!-- </div> -->

The framework consists of four components:

- **Component A — Data Preprocessing** (`src/autoorbit/data`): Loads GNSS/reference orbit CSV
  data, builds residual windows with temporal splitting, and normalizes using training-set
  statistics.
- **Component B — Residual Prediction** (`src/autoorbit/models`): Autoregressive Fourier
  Neural Operator (FNO1d) that predicts orbit residuals from historical windows.
- **Component C — Physics-Informed Loss** (`src/autoorbit/losses`): Interface for coupling
  a High-Precision Orbit Propagator (HPOP) with the learned model. The uploaded repository
  includes the interface contract; the original HPOP implementation is not included in this
  snapshot.
- **Component D — Maneuver Correction** (`src/autoorbit/maneuvers`): Six-element orbital
  correction layer that detects maneuver events and applies Delta-V perturbations in the
  RIC frame using poliastro.

## Project Structure

```text
AutoOrbit/
  configs/
    config.yaml              # training, model, and physics configuration
  scripts/
    train.py                 # training entry point
    evaluate.py              # evaluation entry point
  src/autoorbit/
    data/                    # data loading, preprocessing, temporal splitting
    evaluation/              # inference and metrics
    losses/                  # physics-informed loss interface
    maneuvers/               # maneuver detection and correction
    models/                  # FNO-based residual predictor
    training/                # training loop, callbacks, checkpointing
    utils/                   # configuration and path utilities
  tests/                     # unit tests
  main.py                    # convenience entry point for training
  test.py                    # convenience entry point for evaluation
  pyproject.toml
  requirements.txt
```

## Dependencies

- Python >= 3.10
- PyTorch
- [neuraloperator](https://github.com/neuraloperator/neuraloperator) (Fourier Neural Operator)
- [poliastro](https://github.com/poliastro/poliastro) (astrodynamics)
- [astropy](https://github.com/astropy/astropy)
- pandas, numpy, scikit-learn, matplotlib
- PyYAML
- wandb (optional, disabled by default)

Install dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Data Preparation

The model expects CSV files containing GNSS/reference orbit data with ECI position and
velocity columns. Configure the data path in `configs/config.yaml` under `temporal_split.data_file`.

The preprocessing pipeline (`src/autoorbit/data/preprocess.py`) extracts reference orbit and
residual components from the raw data. The dataset module (`src/autoorbit/data/dataset.py`)
creates temporal sliding windows with a default 8640-step input (~24 hours at 10-second
cadence) and 60-step prediction target (~10 minutes).

**Note:** `example.csv` and maneuver files referenced in the configuration are not included
in this repository snapshot. Users should substitute their own orbit data following the
expected column schema documented in `configs/config.yaml`.

## Training

```bash
python main.py
# or equivalently:
python scripts/train.py
```

To use a custom configuration:

```bash
python scripts/train.py path/to/your_config.yaml
```

Key configurable parameters in `configs/config.yaml`:

| Section | Key | Description |
| --- | --- | --- |
| `dataset` | `input_size` / `target_size` | Sliding window dimensions |
| `model` | `n_modes` / `hidden_channels` / `n_layers` | FNO architecture |
| `physics_loss` | `physics_loss_weight` | Weight for the physics constraint term |
| `temporal_split` | `train_months` / `val_month` / `test_month` | Time-based data split |

Training produces checkpoints under `checkpoints/autoregressive/`, including a
`best_model.pt` (monitored on validation loss) and per-epoch snapshots.

## Evaluation

```bash
python test.py
# or equivalently:
python scripts/evaluate.py
```

To enable maneuver correction during evaluation:

```bash
python scripts/evaluate.py configs/config.yaml --maneuver-correction
```

Evaluation loads the best checkpoint, runs autoregressive prediction on the test split, and
reports MSE metrics. Results are saved to `summary_results.csv`.

## Citation

```bibtex
@inproceedings{autoorbit,
  title     = {{AutoOrbit}: A Physics-Informed Hierarchical Framework for Onboard Orbit Prediction},
  author    = {},
  booktitle = {},
  year      = {},
}
```

## Notes

- Weights & Biases logging is disabled by default. Set `wandb.enabled: true` in
  `configs/config.yaml` to enable it.
- The physics-informed loss module provides a complete interface contract. The original
  HPOP model and precomputed celestial data are not included in this repository snapshot.
  When the physical model is restored, the training loop will automatically incorporate
  physics constraints without code changes.
- Maneuver correction uses poliastro for orbital element conversions. The module supports
  both batch processing and CPU fallback for resource-constrained environments.
