"""Prepare the soybean dataset and train a YOLO classification model."""

import argparse
import random
import shutil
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
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png"}


def prepare_dataset(source_path: Path, output_path: Path, val_split: float, seed: int) -> None:
    """Copy class folders into the train/val layout expected by YOLO-cls."""
    has_training_images = any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in (output_path / "train").rglob("*")
    ) if (output_path / "train").exists() else False
    has_validation_images = any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        for path in (output_path / "val").rglob("*")
    ) if (output_path / "val").exists() else False

    if has_training_images and has_validation_images:
        print(f"Dataset YOLO já existe em {output_path}. Pulando reorganização.")
        return

    random_generator = random.Random(seed)
    counts = {"train": {}, "val": {}}

    for class_name in CLASSES:
        source_class_path = source_path / class_name
        files = sorted(
            file_path
            for file_path in source_class_path.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS
        )
        random_generator.shuffle(files)

        validation_count = int(len(files) * val_split)
        subsets = {
            "val": files[:validation_count],
            "train": files[validation_count:],
        }

        for split, subset in subsets.items():
            destination_class_path = output_path / split / class_name
            destination_class_path.mkdir(parents=True, exist_ok=True)
            for file_path in subset:
                shutil.copy2(file_path, destination_class_path / file_path.name)
            counts[split][class_name] = len(subset)

    print(f"Dataset YOLO-cls criado em {output_path}.")
    print(f"Treino: {sum(counts['train'].values())} imagens")
    print(f"Validação: {sum(counts['val'].values())} imagens")


def train_model(
    dataset_path: Path,
    model_name: str,
    output_name: str,
    epochs: int,
    image_size: int,
    batch_size: int,
    patience: int,
    learning_rate: float,
    seed: int,
) -> Path:
    """Train YOLO-cls and return the path to the best local checkpoint."""
    model = YOLO(model_name)
    model.train(
        data=str(dataset_path),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        patience=patience,
        lr0=learning_rate,
        augment=True,
        name=output_name,
        exist_ok=True,
        seed=seed,
        verbose=True,
    )
    return Path("runs") / "classify" / output_name / "weights" / "best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Dataset original com uma pasta por classe")
    parser.add_argument("--dataset", type=Path, default=Path("soybean_yolo"), help="Dataset no formato YOLO-cls")
    parser.add_argument("--model", default="yolo11n-cls.pt", help="Checkpoint inicial do YOLO")
    parser.add_argument("--output-name", default="yolo11_soja", help="Nome da execução do treinamento")
    parser.add_argument("--save-dir", type=Path, help="Pasta opcional para copiar o best.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.val_split < 1:
        raise ValueError("--val-split deve estar entre 0 e 1")

    prepare_dataset(args.source, args.dataset, args.val_split, args.seed)
    best_model_path = train_model(
        args.dataset,
        args.model,
        args.output_name,
        args.epochs,
        args.image_size,
        args.batch_size,
        args.patience,
        args.learning_rate,
        args.seed,
    )

    if not best_model_path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {best_model_path}")

    print(f"Modelo treinado: {best_model_path}")
    if args.save_dir:
        destination = args.save_dir / "best.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_path, destination)
        print(f"Modelo copiado para: {destination}")


if __name__ == "__main__":
    main()