"""HandplayConfig: typed configuration dataclass composed from domain sections."""
from dataclasses import dataclass

from nablapo.config.schema import opt
from nablapo.tasks.bench.config import BenchConfig

from .arm import ArmConfig
from .g1 import G1Config
from .goals import GoalsConfig
from .obs import ObsConfig
from .reward import RewardConfig
from .scene import SceneConfig
from .throw import ThrowConfig


@dataclass(frozen=True)
class HandplayConfig(ObsConfig, RewardConfig, ThrowConfig, GoalsConfig, G1Config, ArmConfig, SceneConfig, BenchConfig):
    family: str = opt("handplay", "task family", choices=("handplay",))
    env: str = opt("cube", "object", choices=("cube",), bitwise=True)

__all__ = ("ArmConfig", "G1Config", "GoalsConfig", "HandplayConfig", "ObsConfig", "RewardConfig",
           "SceneConfig", "ThrowConfig")
