"""CNN encoders with Transformer or non-attention LSTM caption decoders."""

import torch
from torch import nn
from torchvision import models, transforms


SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class CNNEncoder(nn.Module):
    def __init__(self, backbone="resnet50", pretrained=True):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            network = models.resnet50(weights=weights)
            self.features = nn.Sequential(*list(network.children())[:-2])
            self.feature_dim = network.fc.in_features
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            network = models.efficientnet_b0(weights=weights)
            self.features = network.features
            self.feature_dim = network.classifier[1].in_features
        else:
            raise ValueError(f"Backbone tidak didukung: {backbone}")

        self.freeze()

    def freeze(self):
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def unfreeze_last_block(self):
        self.freeze()
        for parameter in self.features[-1].parameters():
            parameter.requires_grad = True

    def forward(self, images):
        return self.features(images).flatten(2).transpose(1, 2)


from .transformer_decoder import LegacyTransformerDecoder, TransformerDecoder


from .lstm_decoder import LSTMDecoder
from .attention_lstm import AttentionLSTMDecoder


class ImageCaptioner(nn.Module):
    def __init__(self, vocab_size, backbone="resnet50", decoder="transformer",
                 pretrained=True, d_model=512, decoder_layers=4, attention_heads=8,
                 max_length=16, normalize_features=False, dropout=0.1,
                 gpt2_model=None, vocabulary=None, gpt2_config=None,
                 legacy_transformer=False):
        super().__init__()
        self.backbone_name = backbone
        self.decoder_name = decoder
        self.encoder = CNNEncoder(backbone, pretrained=pretrained)
        if decoder == "transformer":
            if legacy_transformer:
                self.decoder = LegacyTransformerDecoder(
                    vocab_size, self.encoder.feature_dim, d_model, decoder_layers,
                    attention_heads, max_length, normalize_features, dropout,
                )
            else:
                self.decoder = TransformerDecoder(
                    vocab_size, self.encoder.feature_dim, d_model, decoder_layers,
                    attention_heads, max_length, normalize_features, dropout,
                    pretrained_model_name_or_path=gpt2_model,
                    vocabulary=vocabulary,
                    gpt2_config=gpt2_config,
                )
        elif decoder == "attention_lstm":
            self.decoder = AttentionLSTMDecoder(vocab_size, self.encoder.feature_dim, d_model, decoder_layers, normalize_features, dropout)
        elif decoder == "lstm":
            self.decoder = LSTMDecoder(vocab_size, self.encoder.feature_dim, d_model, decoder_layers, normalize_features, dropout)
        else:
            raise ValueError(f"Decoder tidak didukung: {decoder}")

    def forward(self, images, tokens):
        return self.decoder(self.encoder(images), tokens)

    def next_logits(self, images, tokens):
        return self.forward(images, tokens)[:, -1, :]


def beam_search(model, image, word_to_id, id_to_word, device, beam_size=3,
                min_words=5, max_words=15, blocked_token_ids=(), block_adjacent_repeat=True, no_repeat_ngram_size=3, encoded_memory=None):
    """Generate one caption with autoregressive beam search."""
    model.eval()
    if no_repeat_ngram_size < 0:
        raise ValueError("no_repeat_ngram_size harus nonnegatif")
    if beam_size < 1 or not 0 <= min_words <= max_words:
        raise ValueError("beam_size harus positif dan 0 <= min_words <= max_words")
    max_words = min(max_words, getattr(model.decoder, "max_length", max_words + 2) - 2)
    if min_words > max_words:
        raise ValueError("min_words melebihi kapasitas checkpoint")
    image = image.unsqueeze(0).to(device)
    bos, eos = word_to_id["<bos>"], word_to_id["<eos>"]
    beams = [([bos], 0.0, False)]
    with torch.inference_mode():
        memory = model.encoder(image) if encoded_memory is None else encoded_memory.to(device)
        for _ in range(max_words + 1):
            candidates = []
            for tokens, score, finished in beams:
                if finished:
                    candidates.append((tokens, score, True))
                    continue
                token_tensor = torch.tensor([tokens], device=device)
                log_probs = torch.log_softmax(model.decoder(memory, token_tensor)[0, -1], dim=-1)
                log_probs[word_to_id["<pad>"]] = -torch.inf
                log_probs[bos] = -torch.inf
                log_probs[word_to_id["<unk>"]] = -torch.inf
                for token_id in blocked_token_ids:
                    log_probs[token_id] = -torch.inf
                # Prevent common decoder collapse such as "di di di".
                if block_adjacent_repeat and len(tokens) > 1:
                    log_probs[tokens[-1]] = -torch.inf
                if len(tokens) - 1 < min_words:
                    log_probs[eos] = -torch.inf
                n = no_repeat_ngram_size
                if n > 0 and len(tokens) >= n:
                    prefix = tokens[-(n - 1):] if n > 1 else []
                    for start in range(len(tokens) - n + 1):
                        if tokens[start:start + n - 1] == prefix:
                            log_probs[tokens[start + n - 1]] = -torch.inf
                if len(tokens) - 1 >= max_words:
                    eos_score = log_probs[eos].clone()
                    log_probs.fill_(-torch.inf)
                    log_probs[eos] = eos_score
                if not torch.isfinite(log_probs).any():
                    continue
                values, indices = torch.topk(log_probs, min(beam_size, log_probs.numel()))
                for value, index in zip(values.tolist(), indices.tolist()):
                    if not torch.isfinite(torch.tensor(value)):
                        continue
                    new_tokens = tokens + [index]
                    candidates.append((new_tokens, score + value, index == eos))
            if not candidates:
                break
            beams = sorted(
                candidates,
                key=lambda item: item[1] / max(len(item[0]) - 1, 1) ** 0.7,
                reverse=True,
            )[:beam_size]
            if all(item[2] for item in beams):
                break

    best = beams[0][0][1:]
    words = [id_to_word[str(token)] for token in best if token != eos]
    return " ".join(words[:max_words]).strip()


def image_transform(image_size=224, augment=False):
    operations = [transforms.Resize((image_size, image_size))]
    if augment:
        operations += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)]
    operations += [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
    return transforms.Compose(operations)
