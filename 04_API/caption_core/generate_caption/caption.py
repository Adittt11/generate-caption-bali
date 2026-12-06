"""CNN captioner inference helpers and command-line generation."""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from caption_core.models.cnn_captioner import ImageCaptioner, beam_search, image_transform
from caption_core.decoding import load_options, trim_incomplete_ending


DEFAULT_CHECKPOINT = PROJECT_ROOT / "caption_core" / "outputs" / "cnn-transformer-tari175" / "model.pt"
GENDER_WORDS = {
    "pria", "wanita", "perempuan", "lelaki", "laki", "cowok", "cewek",
    "ibu", "bapak", "suami", "istri", "isteri", "gadis", "pemuda", "pemudi",
    "putra", "putri", "nenek", "kakek",
}


def choose_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_caption_model(checkpoint=DEFAULT_CHECKPOINT, device="auto"):
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "model.pt"
    saved = torch.load(checkpoint, map_location="cpu")
    config = saved["config"]
    model = ImageCaptioner(
        len(config["vocabulary"]), config["backbone"], config["decoder"],
        pretrained=False, d_model=config["d_model"],
        decoder_layers=config["decoder_layers"],
        attention_heads=config["attention_heads"], max_length=config["max_length"],
        normalize_features=config.get("normalize_features", False),
        dropout=config.get("dropout", 0.1),
        gpt2_config=config.get("gpt2_config"),
        legacy_transformer=(
            config.get("decoder") == "transformer" and "gpt2_config" not in config
        ),
    )
    model.load_state_dict(saved["model_state"])
    runtime_device = choose_device(device)
    model.to(runtime_device).eval()
    model.decode_options = load_options(checkpoint)
    config["decoding_options"] = model.decode_options
    model.image_size = config.get("image_size", 224)
    transform = image_transform(config.get("image_size", 224))
    return model, config["vocabulary"], transform, runtime_device, config


def predict_caption(image, model, vocabulary, id_to_word, device, beam_size=3, min_words=0,
                    max_words=15, neutral_person=False, no_repeat_ngram_size=None, trim_ending=None):
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    else:
        image = image.convert("RGB")
    transform = image_transform(getattr(model, "image_size", 224))
    tensor = transform(image)
    blocked = [index for word, index in vocabulary.items()
               if neutral_person and any(part in GENDER_WORDS
                                         for part in word.lower().strip(".,!?;:").split("-"))]
    options = getattr(model, "decode_options", {})
    repeat_size = options.get("no_repeat_ngram_size", 3) if no_repeat_ngram_size is None else no_repeat_ngram_size
    clean = options.get("trim_incomplete_ending", False) if trim_ending is None else trim_ending
    caption = beam_search(
        model, tensor, vocabulary, id_to_word, device,
        beam_size=beam_size, min_words=min_words, max_words=max_words,
        blocked_token_ids=blocked, no_repeat_ngram_size=repeat_size,
    )
    return trim_incomplete_ending(caption) if clean else caption


def main():
    parser = argparse.ArgumentParser(description="Caption gambar dengan CNN-LSTM atau CNN-Transformer proyek.")
    parser.add_argument("image", help="Path gambar")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--beam-size", type=int, default=3)
    parser.add_argument("--min-words", type=int, default=0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=None)
    parser.add_argument("--trim-incomplete-ending", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--neutral-person", action="store_true")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if checkpoint.is_dir():
        checkpoint /= "model.pt"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint tidak ditemukan: {checkpoint}")
    model, vocabulary, _, device, config = load_caption_model(checkpoint, args.device)
    id_to_word = {str(index): word for word, index in vocabulary.items()}
    print(f"Checkpoint: {checkpoint}")
    print(f"Perangkat: {device}")
    print(predict_caption(args.image, model, vocabulary, id_to_word, device,
                          beam_size=args.beam_size, min_words=args.min_words,
                          max_words=config["max_words"], neutral_person=args.neutral_person,
                          no_repeat_ngram_size=args.no_repeat_ngram_size,
                          trim_ending=args.trim_incomplete_ending))


if __name__ == "__main__":
    main()
