from ultralytics import YOLO
from importlib.resources import files
from functools import lru_cache


class PoseModel:
    """
    Wrapper around Ultralytics YOLO pose model (e.g. yolo11x-pose.pt)
    """

    def __init__(self, device: str | None = None):
        self.device = device
        self._model = self._load_model()

    @classmethod
    @lru_cache(maxsize=1)
    def _load_model(cls):
        """
        Load and cache the YOLO pose model once per process.
        """
        model_path = files("mlrepo.models") / "weights" / "yolo11x-pose.pt"
        return YOLO(str(model_path))

    def predict(self, *args, **kwargs):
        """
        Run pose inference.
        """
        if self.device is not None:
            kwargs.setdefault("device", self.device)

        return self._model.predict(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.predict(*args, **kwargs)
