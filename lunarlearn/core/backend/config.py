import argparse
import os
import warnings
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "lunar_config.yaml"


def _validate_config(config: dict, path: str | Path):
    """Reject values that the backend would misread or fail on with an unclear error."""
    device = config.get("device", "cpu")
    if not isinstance(device, str) or device.lower() not in ("cpu", "gpu"):
        raise ValueError(f"{path}: device must be 'cpu' or 'gpu', got {device!r}")

    # bool is a subclass of int, and NumPy and CuPy accept 32-bit unsigned seeds.
    seed = config.get("seed", 997)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError(f"{path}: seed must be an integer from 0 to {2**32 - 1}, got {seed!r}")

    # A quoted "false" is a non-empty string, so it would count as true.
    for name in ("mixed_precision", "autograd"):
        value = config.get(name, False)
        if not isinstance(value, bool):
            raise ValueError(f"{path}: {name} must be true or false without quotes, got {value!r}")


def load_yaml_config(path: str | Path | None = None) -> dict:
    """Load a YAML mapping from an explicit path or the first available default.

    With no path, try LUNAR_CONFIG, then lunar_config.yaml in the working
    directory, then the config shipped with the package. Warn when LUNAR_CONFIG
    points to a missing file. Return an empty dict when no default file exists
    or the selected file is empty.

    Args:
        path (str or Path, optional): YAML file to load instead of the defaults.

    Returns:
        dict: Settings from the selected file.

    Raises:
        FileNotFoundError: If path is given but the file does not exist.
        ValueError: If the file is not a mapping or has an invalid device, seed,
            mixed_precision or autograd value.
    """
    if path is not None:
        candidates = [Path(path)]
        if not candidates[0].is_file():
            raise FileNotFoundError(f"Config file not found: {path}. Check the path.")
    else:
        candidates = [Path("lunar_config.yaml"), DEFAULT_CONFIG_PATH]
        env_path = os.getenv("LUNAR_CONFIG")
        if env_path:
            candidates.insert(0, Path(env_path))
            if not candidates[0].is_file():
                warnings.warn(
                    f"LUNAR_CONFIG points to a missing file: {env_path}. "
                    "Using the next available config instead.",
                    stacklevel=2,
                )

    for candidate in candidates:
        if candidate.is_file():
            with candidate.open(encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
            if config is None:
                return {}
            if not isinstance(config, dict):
                raise ValueError(
                    f"{candidate}: config must be a YAML mapping of names to values, "
                    f"got {type(config).__name__}"
                )
            _validate_config(config, candidate)
            return config
    return {}


def parse_cli_args() -> dict:
    """Parse LunarLearn options from sys.argv without applying them.

    Returns:
        dict: Options given on the command line. Unknown options are ignored.
    """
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
            if key in ("mixed_precision", "autograd"):
                value = value == "true"
            cli_config[key] = value

    return cli_config


def merge_configs(base: dict, override: dict) -> dict:
    """Merge CLI overrides into YAML base config (CLI wins)."""
    final = base.copy()
    final.update(override)
    return final


def load_config() -> dict:
    """Load YAML configuration with overrides from the caller's command line.

    Importing LunarLearn reads YAML only. To apply command-line settings
    to the running backend, call `apply_config(load_config())` with
    `apply_config` from `lunarlearn.core`. Loading alone changes no state.
    The result includes YAML settings even for options omitted on the
    command line. If YAML requests a GPU and none is available, applying
    the result raises an exception. Pass `--device cpu` to override it.

    Returns:
        dict: YAML settings updated with the command-line options.

    Raises:
        FileNotFoundError: If --config points to a missing file.
        ValueError: If the YAML file contains invalid settings.
    """
    cli = parse_cli_args()
    yaml_cfg = load_yaml_config(cli.get("config"))
    return merge_configs(yaml_cfg, cli)


CONFIG = load_yaml_config()
