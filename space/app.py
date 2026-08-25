"""Gradio demo for soybean grain classification."""

import os
from pathlib import Path

import gradio as gr
from ultralytics import YOLO


MODEL_PATH = Path(os.getenv("MODEL_PATH", "best.pt"))
IMAGE_SIZE = 224

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Modelo não encontrado em {MODEL_PATH}. Coloque best.pt ao lado de app.py "
        "ou defina a variável MODEL_PATH."
    )

model = YOLO(str(MODEL_PATH))


def classify_image(image_path: str) -> dict[str, float]:
    """Return class probabilities for an uploaded image."""
    if not image_path:
        return {}

    result = model.predict(source=image_path, imgsz=IMAGE_SIZE, verbose=False)[0]
    return {
        result.names[index]: float(probability)
        for index, probability in enumerate(result.probs.data)
    }


demo = gr.Interface(
    fn=classify_image,
    inputs=gr.Image(type="filepath", label="Imagem do grão"),
    outputs=gr.Label(num_top_classes=5, label="Predição"),
    title="GrãoVision",
    description="Classificação de grãos de soja com YOLO11n-cls.",
)


if __name__ == "__main__":
    demo.launch()