from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "roadside-combined-v5.pt"
GUARDRAIL_MODEL_PATH = PROJECT_DIR / "models" / "guardrail-specialist.pt"
# A completed local training run takes priority over the bundled checkpoints.
YOLO11_DIR = PROJECT_DIR / "runs" / "yolo11"
if all((YOLO11_DIR / name).is_file() for name in ("ready", "combined.pt", "guardrails.pt")):
    MODEL_PATH = YOLO11_DIR / "combined.pt"
    GUARDRAIL_MODEL_PATH = YOLO11_DIR / "guardrails.pt"
GUARDRAIL_CLASS_ID = 1

# All bundled four-class checkpoints use this class order.
CLASS_NAMES = {
    0: "Zebra Crossing",
    1: "Guardrail",
    2: "Light Pole",
    3: "Speed Breaker",
}

DEFAULT_CONFIDENCE = 0.30
INFERENCE_SIZES = (640, 960)
DEFAULT_INFERENCE_SIZE = 640
