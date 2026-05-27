from pathlib import Path

try:
    import yaml
except ModuleNotFoundError:
    yaml = None


def _find_project_root():
    """Walk up from this file's directory until we find pyproject.toml."""
    current = Path(__file__).resolve().parent
    for _ in range(8):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    # Fallback: assume standard layout with src/ at depth 3
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _find_project_root()
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path=None):
    """Load a YAML configuration file."""
    if yaml is None:
        raise ModuleNotFoundError("PyYAML is required to load config files")

    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_path(path_value):
    """Resolve a repository-relative path from the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path
