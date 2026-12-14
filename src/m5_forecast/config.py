from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Config(BaseModel):
    data_dir: Path = Path("data")
    train_end: int = 1885
    valid_start: int = 1886
    valid_end: int = 1913
    full_end: int = 1913
    horizon: int = Field(default=28, ge=1)
    seed: int = 42
    num_boost_round: int = 3000
    early_stopping_rounds: int = 100
    log_every: int = 100
    lgb_params: dict = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        if not path.exists():
            raise FileNotFoundError(
                f"Конфиг не найден: {path.resolve()}. "
                f"Создайте {path} или передайте --config с правильным путём."
            )
        with path.open() as f:
            return cls(**yaml.safe_load(f))
