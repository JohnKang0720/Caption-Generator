"""Show, Attend and Tell: a frozen CNN encoder and an attention LSTM decoder.

We keep the CNN frozen and train only the decoder and its attention — that's
the part worth building, and it's what produces the per-word heatmaps.
"""
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, images):
        feats = self.backbone(images)              # (B, 512, 7, 7)
        return feats.flatten(2).transpose(1, 2)    # (B, 49, 512)


class Attention(nn.Module):
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.enc = nn.Linear(enc_dim, attn_dim)
        self.dec = nn.Linear(dec_dim, attn_dim)
        self.full = nn.Linear(attn_dim, 1)

    def forward(self, features, hidden):
        scores = self.full(torch.tanh(self.enc(features) + self.dec(hidden).unsqueeze(1))).squeeze(-1)
        alpha = scores.softmax(1)
        context = (alpha.unsqueeze(-1) * features).sum(1)
        return context, alpha


class AttentionDecoder(nn.Module):
    def __init__(self, vocab_size, enc_dim=512, emb_dim=256, dec_dim=512, attn_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.attention = Attention(enc_dim, dec_dim, attn_dim)
        self.lstm = nn.LSTMCell(emb_dim + enc_dim, dec_dim)
        self.init_h = nn.Linear(enc_dim, dec_dim)
        self.init_c = nn.Linear(enc_dim, dec_dim)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(dec_dim, vocab_size)

    def init_state(self, features):
        mean = features.mean(1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, token_emb, features, h, c):
        context, alpha = self.attention(features, h)
        h, c = self.lstm(torch.cat([token_emb, context], 1), (h, c))
        return self.fc(self.dropout(h)), alpha, h, c

    def forward(self, features, captions):
        h, c = self.init_state(features)
        emb = self.embedding(captions)
        logits, alphas = [], []
        for t in range(captions.size(1) - 1):
            out, alpha, h, c = self.step(emb[:, t], features, h, c)
            logits.append(out)
            alphas.append(alpha)
        return torch.stack(logits, 1), torch.stack(alphas, 1)
