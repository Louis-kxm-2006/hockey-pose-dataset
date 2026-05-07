from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "hockeydataset"
DEFAULT_MODEL = PROJECT_DIR / "yolov8n-pose.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def normalized(value: float, size: int) -> float:
    if size <= 0:
        return 0.0
    return min(1.0, max(0.0, value / size))


def blur_score(image_path: Path) -> float:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return 0.0
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def review_image(dataset_dir: Path, split: str, image_path: Path, reason: str) -> None:
    review_dir = dataset_dir / "review_blurry" / split
    review_dir.mkdir(parents=True, exist_ok=True)

    new_name = f"REVIEW_{reason}_{image_path.name}"
    target = review_dir / new_name
    counter = 1
    while target.exists():
        target = review_dir / f"REVIEW_{reason}_{counter:03d}_{image_path.name}"
        counter += 1

    label_path = dataset_dir / "labels" / split / f"{image_path.stem}.txt"
    if label_path.exists():
        try:
            label_path.unlink()
        except PermissionError:
            label_path.write_text("", encoding="ascii")
    try:
        shutil.move(str(image_path), str(target))
    except PermissionError:
        shutil.copy2(str(image_path), str(target))


def label_line(box, keypoints, width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    xc = normalized((x1 + x2) / 2.0, width)
    yc = normalized((y1 + y2) / 2.0, height)
    bw = normalized(x2 - x1, width)
    bh = normalized(y2 - y1, height)

    values = [0, xc, yc, bw, bh]
    for x, y, conf in keypoints:
        visible = 2 if conf >= 0.5 else 1 if conf >= 0.2 else 0
        if visible == 0:
            values.extend([0.0, 0.0, 0])
        else:
            values.extend([normalized(float(x), width), normalized(float(y), height), visible])

    return " ".join(f"{value:.6f}" if isinstance(value, float) else str(value) for value in values)


def annotate_split(
    model: YOLO,
    dataset_dir: Path,
    split: str,
    conf: float,
    blur_threshold: float,
    min_visible_keypoints: int,
) -> tuple[int, int, int]:
    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    annotated = 0
    reviewed = 0
    persons = 0

    for index, image_path in enumerate(images, start=1):
        score = blur_score(image_path)
        if score < blur_threshold:
            review_image(dataset_dir, split, image_path, "BLURRY")
            reviewed += 1
            print(f"[{split} {index}/{len(images)}] review blurry: {image_path.name} score={score:.1f}")
            continue

        result = model.predict(str(image_path), conf=conf, verbose=False)[0]
        height, width = result.orig_shape
        lines: list[str] = []

        if result.boxes is not None and result.keypoints is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            keypoints = result.keypoints.data.cpu().numpy()
            for box, points in zip(boxes, keypoints):
                if len(points) != 17:
                    continue
                visible_count = sum(1 for _, _, point_conf in points if point_conf >= 0.2)
                if visible_count < min_visible_keypoints:
                    continue
                lines.append(label_line(box, points, width, height))

        if not lines:
            review_image(dataset_dir, split, image_path, "NOPOSE")
            reviewed += 1
            print(f"[{split} {index}/{len(images)}] review no pose: {image_path.name}")
            continue

        label_path = label_dir / f"{image_path.stem}.txt"
        label_path.write_text("\n".join(lines) + "\n", encoding="ascii")
        annotated += 1
        persons += len(lines)
        print(f"[{split} {index}/{len(images)}] annotated {len(lines)} person(s): {image_path.name}")

    return annotated, reviewed, persons


def write_pose_yaml(dataset_dir: Path) -> None:
    content = """path: D:/aidatamake/hockeydataset
train: images/train
val: images/val

nc: 1
names:
  0: person

kpt_shape: [17, 3]
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
"""
    (dataset_dir / "data.yaml").write_text(content, encoding="ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label a YOLOv8 pose dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--blur-threshold", type=float, default=25.0)
    parser.add_argument("--min-visible-keypoints", type=int, default=5)
    args = parser.parse_args()

    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}")
        return 1
    if not args.model.exists():
        print(f"Model not found: {args.model}")
        return 1

    model = YOLO(str(args.model))
    totals = {"annotated": 0, "reviewed": 0, "persons": 0}
    for split in ("train", "val"):
        annotated, reviewed, persons = annotate_split(
            model,
            args.dataset,
            split,
            args.conf,
            args.blur_threshold,
            args.min_visible_keypoints,
        )
        totals["annotated"] += annotated
        totals["reviewed"] += reviewed
        totals["persons"] += persons

    write_pose_yaml(args.dataset)
    print(
        "Done. "
        f"Annotated images: {totals['annotated']}; "
        f"review images: {totals['reviewed']}; "
        f"person instances: {totals['persons']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
