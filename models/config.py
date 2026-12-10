"""Load a portable YAML configuration and reject unapproved architecture changes."""

from pathlib import Path
from typing import Any, Dict, Union

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_config(path: Union[str, Path] = DEFAULT_CONFIG) -> Dict[str, Any]:
    import yaml

    with Path(path).open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    validate_model_config(config)
    return config


def validate_model_config(config: Dict[str, Any]) -> None:
    fixed = {
        "input_channels": 3, "input_resolution": 256,
        "wavelet": {"type": "haar", "levels": 1, "boundary": "reject_odd"},
        "pixel_mapping": {"scale": 256, "decimals": 2, "compute_dtype": "float64"},
        "wdrm": {"kernel_size": 3, "padding": "reflect", "embedding_channels": 16,
                 "out_channels": 32, "norm_groups": 8, "eps": 1e-6},
        "backbone": {"name": "resnet18", "pretrained": False, "stem_kernel_size": 3,
                     "stem_stride": 1, "maxpool": False, "feature_dim": 512},
        "classifier": {"hidden_dim": 512, "dropout": 0.3, "num_classes": 2},
    }
    if config.get("model") != fixed:
        raise ValueError("model configuration must match the fixed DOF-Net V2.0 architecture")
