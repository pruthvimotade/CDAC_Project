from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "roadside-combined-v5.pt"
GUARDRAIL_MODEL_PATH = PROJECT_DIR / "models" / "guardrail-specialist.pt"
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
