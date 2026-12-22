"""Sentinel-1 turbine classification. Adapted from Ahmed Al Dulaim's MSc notebook."""
import argparse
from pathlib import Path

DATES = {
    "train": ("2025-04-15", "2025-05-15", "2025-09-05", "2025-10-06", "2025-11-05", "2025-12-05"),
    "val": ("2025-01-15", "2025-08-07"),
    "test": ("2025-02-13", "2025-03-14", "2025-06-14", "2025-07-07"),
}


def extract_patch(vh, row, col):
    """Crop a turbine from linear Sigma0_VH on a preprocessed (y, x) grid."""
    import numpy as np

    if row < 50 or col < 50 or row + 50 >= vh.shape[0] or col + 50 >= vh.shape[1]:
        return None
    crop = np.asarray(vh[row-50:row+51, col-50:col+51])
    db = 10 * np.log10(np.where(crop > 0, crop, np.nan))
    scaled = (np.clip(db, -60, 20) + 60) / 80 * 255
    return np.nan_to_num(scaled, nan=0).astype(np.uint8)


def prepare(source, target, enhance):
    """Split by acquisition date and optionally apply CLAHE to each patch."""
    import shutil
    if enhance:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    target.mkdir(parents=True, exist_ok=False)
    for split, dates in DATES.items():
        for label in ("OFF", "ON"):
            folder = target / split / label
            folder.mkdir(parents=True)
            for date in dates:
                for image in sorted((source / label).glob(f"{date}_*.png")):
                    dest = folder / image.name
                    if enhance:
                        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
                        if gray is None or not cv2.imwrite(str(dest), clahe.apply(gray)):
                            raise ValueError(f"Cannot process {image}")
                    else:
                        shutil.copyfile(image, dest)
            if not any(folder.glob("*.png")):
                raise ValueError(f"No images for {split}/{label}. Check dates and labels.")


def evaluate(model, data, device):
    import numpy as np

    result = model.val(data=str(data.resolve()), split="test", device=device, plots=True)
    matrix = np.asarray(result.confusion_matrix.matrix, dtype=float)
    print(f"Accuracy {result.top1:.2%}")
    for i, label in model.names.items():
        # Ultralytics classification matrices use predicted rows and actual columns.
        tp = matrix[i, i]
        predicted, actual = matrix[i].sum(), matrix[:, i].sum()
        precision = tp / predicted if predicted else 0
        recall = tp / actual if actual else 0
        f1 = 2 * tp / (predicted + actual) if predicted + actual else 0
        print(f"{label}: precision {precision:.2%}, recall {recall:.2%}, F1 {f1:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--clahe", action="store_true")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.source or not args.source.is_dir():
            parser.error("Provide the input patch directory with --source")
        prepare(args.source, args.data, args.clahe)
        return
    from ultralytics import YOLO
    if args.action == "train":
        model = YOLO("yolo26n-cls.pt")
        model.train(data=str(args.data.resolve()), epochs=100, imgsz=128,
                    batch=8, patience=20, device=args.device)
        weights = model.trainer.best
        print(f"Best checkpoint: {weights}")
    else:
        if not args.weights:
            parser.error("Provide a trained checkpoint with --weights")
        weights = args.weights
    evaluate(YOLO(str(weights)), args.data, args.device)


if __name__ == "__main__":
    main()
