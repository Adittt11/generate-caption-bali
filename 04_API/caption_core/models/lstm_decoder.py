"""Main model: pooled CNN features with a recurrent LSTM decoder."""
import torch
from torch import nn

class LSTMDecoder(nn.Module):
    """CNN-LSTM baseline conditioned on pooled image features, without attention."""

    def __init__(self, vocab_size, feature_dim, d_model=512, layers=2, normalize_features=False, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.image_projection = nn.Linear(feature_dim, d_model)
        self.image_norm = nn.LayerNorm(d_model) if normalize_features else nn.Identity()
        self.embedding_dropout = nn.Dropout(dropout)
        self.initial_hidden = nn.Linear(d_model, d_model * layers)
        self.initial_cell = nn.Linear(d_model, d_model * layers)
        self.layers = layers
        self.lstm = nn.LSTM(d_model * 2, d_model, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, memory, tokens):
        image = self.image_norm(self.image_projection(memory.mean(dim=1)))
        batch_size = image.shape[0]
        hidden = self.initial_hidden(image).view(batch_size, self.layers, -1).transpose(0, 1).contiguous()
        cell = self.initial_cell(image).view(batch_size, self.layers, -1).transpose(0, 1).contiguous()
        words = self.embedding_dropout(self.token_embedding(tokens))
        repeated_image = image.unsqueeze(1).expand(-1, words.shape[1], -1)
        decoded, _ = self.lstm(torch.cat((words, repeated_image), dim=-1), (hidden, cell))
        return self.output(decoded)


