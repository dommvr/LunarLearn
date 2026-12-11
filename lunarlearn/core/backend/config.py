import argparse
import os
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "lunar_config.yaml"


def load_yaml_config(path: str | Path | None = None) -> dict:
    """Load a YAML mapping from an explicit path or the first available default.

    With no path, try LUNAR_CONFIG, then lunar_config.yaml in the working
    directory, then the config shipped with the package. Return an empty dict
    when no file exists or the selected file is empty.
    """
    if path:
        candidates = [Path(path)]
    else:
        candidates = [Path("lunar_config.yaml"), DEFAULT_CONFIG_PATH]
        env_path = os.getenv("LUNAR_CONFIG")
        if env_path:
            candidates.insert(0, Path(env_path))

    for candidate in candidates:
        if candidate.is_file():
            with candidate.open(encoding="utf-8") as config_file:
                return yaml.safe_load(config_file) or {}
    return {}


def parse_cli_args() -> dict:
    """Parse CLI overrides (used for runtime config tweaking)."""
    parser = argparse.ArgumentParser(description="LunarLearn Config Override")

    parser.add_argument("--config", type=str, help="Path to YAML config file")
    parser.add_argument("--device", type=str, choices=["cpu", "gpu"], help="Device to use")
    parser.add_argument("--dtype", type=str, choices=["float32", "float64"], help="Floating point precision")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--mixed_precision", type=str, choices=["true", "false"], help="Enable mixed precision")
    parser.add_argument("--safe_factor", type=float, help="Memory safety factor")
    parser.add_argument("--scaling_factor", type=int, help="Loss scaling factor")
    parser.add_argument("--autograd", type=str, choices=["true", "false"], help="Enable autograd")

    args, _ = parser.parse_known_args()

    cli_config = {}
    for key, value in vars(args).items():
        if value is not None:
            # Cast booleans properly
            if value == "true":
                value = True
            elif value == "false":
                value = False
            cli_config[key] = value

    return cli_config


def merge_configs(base: dict, override: dict) -> dict:
    """Merge CLI overrides into YAML base config (CLI wins)."""
    final = base.copy()
    final.update(override)
    return final


def load_config() -> dict:
    """Load YAML configuration with overrides from the caller's command line."""
    cli = parse_cli_args()
    yaml_cfg = load_yaml_config(cli.get("config"))
    return merge_configs(yaml_cfg, cli)


CONFIG = load_yaml_config()
