"""Train and evaluate the general YOLO11 detector and guardrail specialist."""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics.utils import YAML
from ultralytics import YOLO

from config.config import CLASS_NAMES, PROJECT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, help="Parent of combined/ and guardrails/")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "runs/yolo11")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "ready").exists():
        parser.error("This run is complete. Use a fresh --output for another experiment.")
    weights = output / "yolo11n.pt"
    if not weights.exists():
        weights = "yolo11n.pt"
    datasets = {"combined": list(CLASS_NAMES.values()), "guardrails": ["Guardrail"]}
    for name, labels in datasets.items():
        root = (args.datasets / name).resolve()
        config = YAML.load(root / "data.yaml")
        if config["names"] != labels:
            raise ValueError(f"Check the class order in {root}")
        config["path"] = str(root)
        for split in ("train", "val", "test"):
            if not (root / config[split]).is_dir():
                raise FileNotFoundError(root / config[split])
        YAML.save(output / f"{name}.yaml", config)

    for name in datasets:
        best = output / name / "weights/best.pt"
        last = best.with_name("last.pt")
        data = str(output / f"{name}.yaml")
        finished = output / f"{name}.trained"
        if not finished.exists():
            if last.exists() and YOLO(last).ckpt["epoch"] >= 0:
                YOLO(last).train(resume=True, device=args.device)
            else:
                model = YOLO(weights)
                model.train(data=data, project=str(output), name=name, exist_ok=True,
                            epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                            device=args.device, workers=0, cache=False, plots=False,
                            freeze=10, optimizer="AdamW", close_mosaic=2)
            if not best.is_file():
                raise FileNotFoundError(best)
            finished.touch()
        weights = best
    for name, labels in datasets.items():
        best = output / name / "weights/best.pt"
        model = YOLO(best)
        if list(model.names.values()) != labels:
            raise ValueError(f"Unexpected classes in {best}")
        metrics = model.val(data=str(output / f"{name}.yaml"), split="test",
                            device=args.device, imgsz=args.imgsz, batch=args.batch, iou=0.50, workers=0,
                            plots=False, project=str(output), name=f"{name}-test")
        report = {key: float(value) for key, value in metrics.results_dict.items()}
        (output / f"{name}-metrics.json").write_text(json.dumps(report, indent=2))
        if metrics.box.map50 <= 0:
            raise RuntimeError(f"No usable detections for {name}")
    for name in datasets:
        shutil.copyfile(output / name / "weights/best.pt", output / f"{name}.pt")
    (output / "ready").touch()


if __name__ == "__main__":
    main()
