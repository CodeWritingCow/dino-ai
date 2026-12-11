"""dinoai - train an AI to play Chrome's Dino game and drive the real game from Python."""
from .features import ACTIONS, N_ACTIONS, N_FEATURES, features
from .policy import MLPPolicy

__all__ = ["ACTIONS", "N_ACTIONS", "N_FEATURES", "features", "MLPPolicy",
           "DinoBrowser", "DinoSim"]


def __getattr__(name):  # lazy: don't require playwright / a C compiler unless used
    if name == "DinoBrowser":
        from .browser import DinoBrowser
        return DinoBrowser
    if name == "DinoSim":
        from .sim import DinoSim
        return DinoSim
    raise AttributeError(name)
