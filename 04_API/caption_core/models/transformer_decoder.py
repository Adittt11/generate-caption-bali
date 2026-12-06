"""GPT-2 decoder with cross-attention to spatial image features."""

import torch
from torch import nn


class LegacyTransformerDecoder(nn.Module):
    """Keep loading checkpoints created before the GPT-2 decoder migration."""

    def __init__(
        self, vocab_size, feature_dim, d_model=512, layers=4, heads=8,
        max_length=16, normalize_features=False, dropout=0.1,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.feature_projection = nn.Linear(feature_dim, d_model)
        self.image_norm = nn.LayerNorm(d_model) if normalize_features else nn.Identity()
        self.embedding_dropout = nn.Dropout(dropout)
        self.image_position_embedding = nn.Parameter(torch.zeros(1, d_model, 7, 7))
        nn.init.trunc_normal_(self.image_position_embedding, std=0.02)
        block = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(block, num_layers=layers)
        self.output = nn.Linear(d_model, vocab_size)
        self.max_length = max_length

    def project_image_grid(self, memory):
        grid_size = int(memory.shape[1] ** 0.5)
        visual = self.image_norm(self.feature_projection(memory))
        visual = visual.transpose(1, 2).reshape(memory.shape[0], -1, grid_size, grid_size)
        positions = self.image_position_embedding
        if positions.shape[-2:] != (grid_size, grid_size):
            positions = torch.nn.functional.interpolate(
                positions, size=(grid_size, grid_size), mode="bilinear", align_corners=False
            )
        return (visual + positions).flatten(2).transpose(1, 2)

    def forward(self, memory, tokens):
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device).unsqueeze(0)
        target = self.embedding_dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        target_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        decoded = self.decoder(
            target,
            self.project_image_grid(memory),
            tgt_mask=target_mask,
            tgt_key_padding_mask=tokens.eq(0),
        )
        return self.output(decoded)


class TransformerDecoder(nn.Module):
    """Adapt GPT-2 to the caption vocabulary and attend to spatial CNN features."""

    def __init__(
        self,
        vocab_size,
        feature_dim,
        d_model=512,
        layers=4,
        heads=8,
        max_length=16,
        normalize_features=False,
        dropout=0.1,
        pretrained_model_name_or_path=None,
        vocabulary=None,
        gpt2_config=None,
    ):
        super().__init__()
        from transformers import GPT2Config, GPT2Model, GPT2TokenizerFast

        if gpt2_config is not None:
            config = GPT2Config.from_dict(gpt2_config)
            if not config.add_cross_attention or config.vocab_size != vocab_size:
                raise ValueError("Konfigurasi GPT-2 tidak cocok dengan decoder caption")
            transformer = GPT2Model(config)
            source_embeddings = None
        elif pretrained_model_name_or_path is not None:
            if vocabulary is None:
                raise ValueError("Vocabulary dibutuhkan untuk inisialisasi embedding GPT-2")
            config = GPT2Config.from_pretrained(pretrained_model_name_or_path)
            config.add_cross_attention = True
            config.embd_pdrop = dropout
            config.attn_pdrop = dropout
            config.resid_pdrop = dropout
            transformer = GPT2Model.from_pretrained(
                pretrained_model_name_or_path, config=config
            )
            source_embeddings = transformer.wte.weight.detach()
            tokenizer = GPT2TokenizerFast.from_pretrained(pretrained_model_name_or_path)
        else:
            config = GPT2Config(
                vocab_size=vocab_size,
                n_positions=max_length,
                n_ctx=max_length,
                n_embd=d_model,
                n_layer=layers,
                n_head=heads,
                add_cross_attention=True,
                embd_pdrop=dropout,
                attn_pdrop=dropout,
                resid_pdrop=dropout,
            )
            transformer = GPT2Model(config)
            source_embeddings = None

        if config.n_positions < max_length:
            raise ValueError(
                f"GPT-2 hanya mendukung {config.n_positions} posisi, "
                f"tetapi max_length={max_length}"
            )
        if source_embeddings is not None:
            embedding_weights = self._initialize_vocabulary_embeddings(
                vocabulary, tokenizer, source_embeddings, vocab_size
            )
        else:
            embedding_weights = None

        self.transformer = transformer
        self.transformer.wte = nn.Embedding(vocab_size, config.n_embd, padding_idx=0)
        if embedding_weights is not None:
            with torch.no_grad():
                self.transformer.wte.weight.copy_(embedding_weights)
        self.transformer.config.vocab_size = vocab_size
        if vocabulary is not None:
            self.transformer.config.pad_token_id = vocabulary["<pad>"]
            self.transformer.config.bos_token_id = vocabulary["<bos>"]
            self.transformer.config.eos_token_id = vocabulary["<eos>"]
        self.output = nn.Linear(config.n_embd, vocab_size, bias=False)
        self.output.weight = self.transformer.wte.weight

        self.feature_projection = nn.Linear(feature_dim, config.n_embd)
        self.image_norm = nn.LayerNorm(config.n_embd) if normalize_features else nn.Identity()
        self.image_position_embedding = nn.Parameter(torch.zeros(1, config.n_embd, 7, 7))
        nn.init.trunc_normal_(self.image_position_embedding, std=0.02)
        self.max_length = max_length

    @staticmethod
    def _initialize_vocabulary_embeddings(vocabulary, tokenizer, source_embeddings, vocab_size):
        if len(vocabulary) != vocab_size or set(vocabulary.values()) != set(range(vocab_size)):
            raise ValueError("Vocabulary caption harus memetakan setiap ID tepat satu kali")
        weights = source_embeddings.new_empty((vocab_size, source_embeddings.shape[1]))
        fallback_id = tokenizer.eos_token_id
        with torch.no_grad():
            for word, token_id in vocabulary.items():
                if word == "<pad>":
                    weights[token_id].zero_()
                    continue
                if word in {"<bos>", "<eos>", "<unk>"}:
                    pieces = [fallback_id]
                else:
                    pieces = tokenizer.encode(f" {word}", add_special_tokens=False)
                    if not pieces:
                        pieces = [fallback_id]
                weights[token_id] = source_embeddings[pieces].mean(dim=0)
        return weights

    def project_image_grid(self, memory):
        grid_size = int(memory.shape[1] ** 0.5)
        if grid_size * grid_size != memory.shape[1]:
            raise ValueError("Fitur gambar harus berupa grid spasial persegi")
        visual = self.image_norm(self.feature_projection(memory))
        visual = visual.transpose(1, 2).reshape(memory.shape[0], -1, grid_size, grid_size)
        positions = self.image_position_embedding
        if positions.shape[-2:] != (grid_size, grid_size):
            positions = torch.nn.functional.interpolate(
                positions, size=(grid_size, grid_size), mode="bilinear", align_corners=False
            )
        return (visual + positions).flatten(2).transpose(1, 2)

    def forward(self, memory, tokens):
        if tokens.shape[1] > self.max_length:
            raise ValueError(f"Panjang token melebihi max_length={self.max_length}")
        visual = self.project_image_grid(memory)
        output = self.transformer(
            input_ids=tokens,
            attention_mask=tokens.ne(0),
            encoder_hidden_states=visual,
            encoder_attention_mask=torch.ones(
                visual.shape[:2], dtype=torch.long, device=visual.device
            ),
            use_cache=False,
            return_dict=True,
        )
        return self.output(output.last_hidden_state)
