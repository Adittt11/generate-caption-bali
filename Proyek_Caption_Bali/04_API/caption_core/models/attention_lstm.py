"""Spatial soft attention and an LSTM decoder trained from project captions."""
import torch
from torch import nn


class AttentionLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, feature_dim, d_model=256, layers=1,
                 normalize_features=True, dropout=0.3):
        super().__init__()
        self.layers = layers
        self.sampling_probability = 0.0
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.image_projection = nn.Linear(feature_dim, d_model)
        self.image_norm = nn.LayerNorm(d_model) if normalize_features else nn.Identity()
        self.visual_key = nn.Linear(d_model, d_model, bias=False)
        self.hidden_query = nn.Linear(d_model, d_model, bias=False)
        self.attention_score = nn.Linear(d_model, 1, bias=False)
        self.context_gate = nn.Linear(d_model, d_model)
        self.initial_hidden = nn.Linear(d_model, d_model * layers)
        self.initial_cell = nn.Linear(d_model, d_model * layers)
        self.cells = nn.ModuleList([
            nn.LSTMCell(d_model * 2 if index == 0 else d_model, d_model)
            for index in range(layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.fusion = nn.Linear(d_model * 3, d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, memory, tokens):
        visual = self.image_norm(self.image_projection(memory))
        keys = self.visual_key(visual)
        summary = visual.mean(dim=1)
        batch = memory.shape[0]
        hidden = list(torch.tanh(self.initial_hidden(summary)).view(batch, self.layers, -1).unbind(1))
        cell = list(torch.tanh(self.initial_cell(summary)).view(batch, self.layers, -1).unbind(1))
        embeddings = self.dropout(self.token_embedding(tokens))
        predictions, attentions = [], []
        for index in range(tokens.shape[1]):
            word = embeddings[:, index]
            if self.training and index > 0 and self.sampling_probability > 0:
                previous = predictions[-1].detach().clone()
                previous[:, [0, 1, 3]] = -torch.inf
                sampled = previous.argmax(dim=-1)
                use_sample = (torch.rand(batch, device=tokens.device) < self.sampling_probability) & tokens[:, index].ge(4)
                replacement = self.dropout(self.token_embedding(sampled))
                word = torch.where(use_sample.unsqueeze(-1), replacement, word)
            query = self.hidden_query(hidden[-1]).unsqueeze(1)
            weights = self.attention_score(torch.tanh(keys + query)).squeeze(-1).softmax(dim=1)
            context = torch.bmm(weights.unsqueeze(1), visual).squeeze(1)
            context = torch.sigmoid(self.context_gate(hidden[-1])) * context
            value = torch.cat((word, context), dim=-1)
            for layer, recurrent in enumerate(self.cells):
                hidden[layer], cell[layer] = recurrent(value, (hidden[layer], cell[layer]))
                value = self.dropout(hidden[layer])
            fused = torch.tanh(self.fusion(torch.cat((hidden[-1], context, word), dim=-1)))
            predictions.append(self.output(self.dropout(fused)))
            attentions.append(weights.detach())
        self.last_attention = torch.stack(attentions, dim=1)
        return torch.stack(predictions, dim=1)
