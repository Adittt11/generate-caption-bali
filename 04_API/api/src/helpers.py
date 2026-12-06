"""Load the trained model and prepare inference."""
import os
from pathlib import Path

from caption_core.generate_caption.caption import load_caption_model, predict_caption

ROOT = Path(__file__).resolve().parents[2]


def load_predictor():
    model_dir = Path(
        os.getenv("CAPTION_MODEL_DIR", "caption_core/outputs/cnn-gpt2-tari175")
    ).expanduser()
    model_dir = (ROOT / model_dir).resolve()
    checkpoint = model_dir / "model.pt" if model_dir.is_dir() else model_dir
    if not checkpoint.is_file():
        raise RuntimeError(f"Checkpoint tidak ditemukan: {checkpoint}")
    model, vocab, _, device, config = load_caption_model(checkpoint, os.getenv("CAPTION_DEVICE", "auto"))
    reverse = {str(index): word for word, index in vocab.items()}

    def predict(image):
        return predict_caption(
            image, model, vocab, reverse, device,
            min_words=0, max_words=config["max_words"],
        )

    language_model = config.get("language_model", model.decoder_name)
    metadata = {
        "backend": "cnn",
        "model_id": f"CNN-{language_model}",
        "model_path": str(checkpoint),
        "device": str(device),
    }
    return predict, metadata
