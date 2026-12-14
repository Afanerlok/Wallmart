from pathlib import Path

import pytest

from m5_forecast.config import Config


def test_config_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "data_dir: data/raw\nhorizon: 28\nlgb_params:\n  objective: tweedie\n",
        encoding="utf-8",
    )
    
    cfg = Config.from_yaml(config_file)
    
    assert cfg.horizon == 28
    assert cfg.lgb_params["objective"] == "tweedie"
    assert cfg.data_dir == Path("data/raw")


def test_config_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Config.from_yaml(tmp_path / "missing.yaml")