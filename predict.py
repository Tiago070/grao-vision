"""Run YOLO classification inference on one image or a folder."""

import argparse
from pathlib import Path

from ultralytics import YOLO


CLASSES = ["broken", "immature", "intact", "skin_damaged", "spotted"]
CLASS_NAMES = {
    "broken": "Quebrado",
    "immature": "Imaturo",
    "intact": "Intacto",
    "skin_damaged": "Casca Danificada",
    "spotted": "Manchado",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def predict_image(model: YOLO, image_path: Path, image_size: int) -> tuple[str, float]:
    """Predict the class and confidence for one image."""
    result = model.predict(source=str(image_path), imgsz=image_size, verbose=False)[0]
    class_id = int(result.probs.top1)
    class_name = result.names[class_id]
    confidence = float(result.probs.top1conf)
    return class_name, confidence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Caminho para o checkpoint best.pt")
    parser.add_argument("--source", type=Path, required=True, help="Imagem ou pasta de imagens")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source.exists():
        raise FileNotFoundError(f"Imagem ou pasta não encontrada: {args.source}")

    model = YOLO(str(args.model))
    image_paths = (
        [args.source]
        if args.source.is_file()
        else sorted(
            path
            for path in args.source.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )

    if not image_paths:
        raise ValueError(f"Nenhuma imagem encontrada em {args.source}")

    for image_path in image_paths:
        class_name, confidence = predict_image(model, image_path, args.image_size)
        display_name = CLASS_NAMES.get(class_name, class_name)
        print(f"{image_path}: {display_name} ({confidence * 100:.1f}%)")


if __name__ == "__main__":
    main()