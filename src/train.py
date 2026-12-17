import argparse
import os
import sys
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLO Training Script for Defect Check"
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="Target dataset name in datasets/YOLO/",
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs"
    )
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device (e.g. 0, cpu, atau auto)",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="yolov8n.pt",
        help="Base pretrained model name or path",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Initial learning rate (e.g. 0.01 for SGD, 0.001 for Adam/AdamW)",
    )
    parser.add_argument(
        "--lrf",
        type=float,
        default=0.01,
        help="Final learning rate fraction (final_lr = lr0 * lrf)",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=float,
        default=3.0,
        help="Warmup epochs for gradient stabilization",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="auto",
        help="Optimizer name (auto, SGD, Adam, AdamW, RMSProp)",
    )

    parser.add_argument("--degrees", type=float, default=15.0, help="Rotation degrees")
    parser.add_argument("--scale", type=float, default=0.15, help="Scale factor")
    parser.add_argument(
        "--translate", type=float, default=0.1, help="Translation factor"
    )
    parser.add_argument(
        "--fliplr", type=float, default=0.5, help="Flip left-right probability"
    )
    parser.add_argument("--hsv_h", type=float, default=0.015, help="HSV Hue fraction")
    parser.add_argument(
        "--hsv_s", type=float, default=0.7, help="HSV Saturation fraction"
    )
    parser.add_argument("--hsv_v", type=float, default=0.4, help="HSV Value fraction")
    parser.add_argument(
        "--mosaic", type=float, default=1.0, help="Mosaic augmentation probability"
    )
    parser.add_argument(
        "--cos_lr",
        action="store_true",
        help="Use cosine learning rate scheduler for enhanced convergence",
    )
    parser.add_argument(
        "--close_mosaic",
        type=int,
        default=10,
        help="Disable mosaic augmentation for the final N epochs",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=100,
        help="Early stopping patience epochs",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0005,
        help="Weight decay L2 regularization",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Dropout regularization in detection head",
    )
    parser.add_argument(
        "--box",
        type=float,
        default=7.5,
        help="Bounding box loss gain weight",
    )
    parser.add_argument(
        "--cls",
        type=float,
        default=0.5,
        help="Classification loss gain weight",
    )
    parser.add_argument(
        "--dfl",
        type=float,
        default=1.5,
        help="Distribution Focal Loss (DFL) gain weight",
    )
    parser.add_argument(
        "--mixup",
        type=float,
        default=0.0,
        help="Mixup augmentation blend probability",
    )
    parser.add_argument(
        "--erasing",
        type=float,
        default=0.0,
        help="Random erasing augmentation probability",
    )
    parser.add_argument(
        "--cache",
        type=str,
        default="auto",
        help="Dataset cache mode (auto, ram, disk, false)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2 if os.name == "nt" else 4,
        help="Dataloader worker count (default 2 on Windows to save RAM)",
    )
    parser.add_argument(
        "--max_det",
        type=int,
        default=50,
        help="Maximum detections per image during validation",
    )

    return parser.parse_args()


def resolve_device(device_arg: str):
    """'auto' → GPU 0 bila CUDA tersedia, selain itu 'cpu'. Nilai eksplisit tetap dihormati."""
    value = str(device_arg).strip()
    if value.lower() in ("", "auto"):
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return int(value) if value.isdigit() else value


def resolve_cache_mode(cache_arg: str, yaml_path: Path):
    """Pilih 'ram' untuk dataset ringan (<1.5 GB) atau 'disk' untuk dataset besar."""
    value = str(cache_arg or "auto").strip().lower()
    if value in ("ram", "disk"):
        return value
    if value in ("false", "0", "none", "no", "off"):
        return False
    if value == "true":
        return True

    total_bytes = 0
    dataset_root = yaml_path.parent
    for split_name in ("train", "val"):
        img_dir = dataset_root / split_name / "images"
        if img_dir.exists():
            with os.scandir(img_dir) as entries:
                for entry in entries:
                    if entry.is_file():
                        total_bytes += entry.stat().st_size
    return "ram" if total_bytes < int(1.5 * 1024 * 1024 * 1024) else "disk"


def run_training():
    args = parse_args()
    target = args.target
    yaml_path = BASE_DIR / "datasets" / "YOLO" / target / "data.yaml"

    if not yaml_path.exists():
        print(
            f"[ERROR] Dataset '{target}' tidak ditemukan di '{yaml_path}'! Training dibatalkan."
        )
        sys.exit(1)

    print(f"[INFO] Dataset '{target}' ditemukan ({yaml_path}). Memulai training...")

    models_dir = BASE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    chosen = args.base_model
    base_model_file = chosen

    if Path(chosen).exists():
        base_model_file = str(Path(chosen))
    elif (BASE_DIR / chosen).exists():
        base_model_file = str(BASE_DIR / chosen)
    elif (models_dir / chosen).exists():
        base_model_file = str(models_dir / chosen)
    elif (BASE_DIR / "yolo26n.pt").exists():
        base_model_file = str(BASE_DIR / "yolo26n.pt")
    elif (models_dir / "yolo11n.pt").exists():
        base_model_file = str(models_dir / "yolo11n.pt")
    elif (models_dir / "yolov8n.pt").exists():
        base_model_file = str(models_dir / "yolov8n.pt")

    print(f"[INFO] Menggunakan Base Model: {base_model_file}")
    model = YOLO(base_model_file)

    device_param = resolve_device(args.device)
    cache_param = resolve_cache_mode(args.cache, yaml_path)
    workers_param = max(0, int(args.workers))
    max_det_param = max(1, int(args.max_det))
    print(
        f"[INFO] Device training: {device_param} | cache={cache_param} | workers={workers_param} | max_det={max_det_param}"
    )

    train_kwargs = {
        "data": str(yaml_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": device_param,
        "cache": cache_param,
        "workers": workers_param,
        "max_det": max_det_param,
        "amp": device_param != "cpu",
        "project": str(models_dir),
        "name": f"run_{target.lower()}_check",
        "lr0": args.lr0,
        "lrf": args.lrf,
        "cos_lr": args.cos_lr,
        "close_mosaic": args.close_mosaic,
        "patience": args.patience,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "box": args.box,
        "cls": args.cls,
        "dfl": args.dfl,
        "warmup_epochs": args.warmup_epochs,
        "degrees": args.degrees,
        "scale": args.scale,
        "translate": args.translate,
        "fliplr": args.fliplr,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "erasing": args.erasing,
    }
    if args.optimizer and args.optimizer.strip().lower() != "auto":
        train_kwargs["optimizer"] = args.optimizer.strip()

    model.train(**train_kwargs)
    print(
        f"[BERHASIL] Training '{target}' selesai! Hasil tersimpan di models/run_{target.lower()}_check"
    )


if __name__ == "__main__":
    run_training()
