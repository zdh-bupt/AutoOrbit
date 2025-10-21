# AutoOrbit

This repository is created to accompany our SIGMOD 2026 submission. It documents the full implementation of AutoOrbit and provides a breakdown of all core source modules, as listed below.

---

## Project Structure

| Module | File | Description |
|--------|------|-------------|
| Configuration | `config.yaml` | Central configuration for dataset, model, physics_informed loss, and training settings. |
| Callbacks | `callback.py` | Implements progress logging, learning rate scheduling, epoch-level backup, and checkpoint saving. |
| Preprocessing | `preprocess.py` | Provides auxiliary utilities for residual preprocessing and CSV handling (restricted to `example.csv`). |
| Dataset | `dataset.py` | Loads orbit residuals and reference trajectories, normalizes data, and performs the 2024 time-based split. |
| Model | `model.py` | Defines the FNO-based model used for orbit  prediction. |
| Physics-Informed Loss | `physics_informed_loss.py` | Applies acceleration consistency based on physical laws using sampled interior points in the prediction window. |
| Maneuver Correction | `maneuver_correction.py` | Applies inferred state correction during maneuver intervals using six-element updates. |
| Training Controller | `trainer.py` | Handles the autoregressive training loop and integrates physics_informed loss scheduling. |
| Training Entry Point | `main.py` | Executes the end-to-end training workflow using the configuration file and callback stack. |
| Evaluation Script | `test.py` | Runs inference on the test set and outputs summary evaluation files. |
| Dependencies | `requirements.txt` | Lists all external libraries required to run the project. |

---
