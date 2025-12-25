from ultralytics import YOLO
from importlib.resources import files
from functools import lru_cache

class NumberClassifierModel:
    """
    Thin wrapper around Ultralytics YOLO number classifier model.
    """

    def __init__(self, device: str | None = None):
        self.device = device
        self._model = self._load_model()

    @classmethod
    @lru_cache(maxsize=1)
    def _load_model(cls):
        """
        Load and cache the YOLO model exactly once per process.
        """
        model_path = files("mlrepo.models") / "weights" / "number_classifier_model.pt"
        return YOLO(str(model_path))

    def predict(self, *args, **kwargs):
        """
        Proxy predict to underlying YOLO model.
        """
        if self.device is not None:
            kwargs.setdefault("device", self.device)

        return self._model.predict(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        """
        Optional: allow model(...) syntax.
        """
        return self.predict(*args, **kwargs)
