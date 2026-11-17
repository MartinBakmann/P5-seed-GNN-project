from dataclasses import dataclass, asdict

from envs import consts


# Frozen: Once instantiated you cannot modify values
@dataclass(frozen=True)
class ExperimentConfig:
    hidden_channels: int = 32

    layers: int = 2
    dropout: float = 0.2
    learning_rate: float = 0.001

    max_epochs: int = 500
    num_seeds: int = 50

    dataset = consts.DATASETS["Cora"]
    name: str = ""  # File/nameof experiment

    def to_dict(self) -> dict:
        return asdict(self)
