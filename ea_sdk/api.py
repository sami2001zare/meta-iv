from abc import ABC, abstractmethod


class Model(ABC):
    @abstractmethod
    def __init__(self, artifacts_dir):
        """Load packaged assets."""

    @abstractmethod
    def reset(self, seed):
        """Reset mutable inference state."""

    @abstractmethod
    def update(self, window, now) -> int:
        """Predict using a one-row feature window; now is an opaque positional index."""
