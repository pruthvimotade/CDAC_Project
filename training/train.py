"""Fine-tune a separate four-class YOLOv8 checkpoint."""

import argparse
from pathlib import Path

from config.config import MODEL_PATH, PROJECT_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="combined dataset YAML")
    parser.add_argument("--weights", type=Path, default=MODEL_PATH, help="local starting checkpoint")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, mps, or an available CUDA device ID")
    parser.add_argument("--freeze", type=int, default=0, help="number of initial layers to freeze")
    parser.add_argument("--project", type=Path, default=PROJECT_DIR / "runs" / "training")
    args = parser.parse_args()

    for path in (args.data, args.weights):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if min(args.epochs, args.imgsz, args.batch) < 1 or args.freeze < 0:
        parser.error("Epochs, image size and batch must be positive. Freeze cannot be negative.")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    model.train(
        data=str(args.data.resolve()),
        device=args.device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        workers=0,
        project=str(args.project.resolve()),
        name="four-class",
        plots=False,
    )
    print(f"Candidate checkpoint saved to {model.trainer.best}")


if __name__ == "__main__":
    main()
