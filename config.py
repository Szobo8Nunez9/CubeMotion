"""Local configuration and model acquisition."""
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.request import urlopen
from tempfile import NamedTemporaryFile
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def ensure_model(model: Path = MODEL, url: str = MODEL_URL) -> Path:
    if model.exists() and zipfile.is_zipfile(model):
        return model
    model.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=model.parent, delete=False) as temp:
        target = Path(temp.name)
    try:
        with urlopen(url, timeout=20) as response, target.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if not zipfile.is_zipfile(target):
            raise ValueError("The downloaded hand model is not a valid task bundle")
        target.replace(model)
    finally:
        target.unlink(missing_ok=True)
    return model


@dataclass
class Settings:
    camera: int = 0
    mirror: bool = True
    extend_score: float = 0.74
    curl_score: float = 0.56
    pinch_on: float = 0.28
    pinch_off: float = 0.40
    confidence: float = 0.65
    tracking_confidence: float = 0.55
    debounce: float = 0.065
    dwell: float = 0.65
    cooldown: float = 1.2
    lost_grace: float = 0.22
    smoothing: float = 0.055
    drag_deadzone: float = 8
    snap_angle: float = 43
    rotation: float = 1.0
    orbit_horizontal: float = 310
    orbit_vertical: float = 230
    zoom_sensitivity: float = 2.0
    orbit_deadzone: float = 0.012
    zoom_deadzone: float = 0.012
    smoothing_boost: float = 4.0
    reach_x: float = 0.65
    reach_y: float = 0.65
    preset: str = "Balanced"
    horizontal_margin: float = 0.12
    vertical_margin: float = 0.14

    @classmethod
    def load(cls) -> "Settings":
        path = ROOT / "settings.json"
        if not path.exists():
            return cls()
        values = json.loads(path.read_text())
        return cls(**{item.name: values[item.name] for item in fields(cls) if item.name in values})

    def save(self) -> None:
        path = ROOT / "settings.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(vars(self), indent=2))
        temp.replace(path)

    def apply_preset(self, name: str) -> None:
        if name == "Custom":
            self.preset = name
            return
        index = ("Precision", "Balanced", "Fast").index(name)
        self.preset = name
        self.orbit_horizontal = (220, 310, 460)[index]
        self.orbit_vertical = (165, 230, 340)[index]
        self.rotation = (.8, 1., 1.5)[index]
        self.zoom_sensitivity = (1.4, 2., 3.2)[index]
        self.smoothing = (.095, .055, .030)[index]
        self.orbit_deadzone = self.zoom_deadzone = (.018, .012, .007)[index]
        self.drag_deadzone = (12, 8, 5)[index]
        self.snap_angle = (51, 43, 36)[index]

