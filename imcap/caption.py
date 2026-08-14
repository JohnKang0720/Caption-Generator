"""Greedy caption generation, returning the attention map for each word."""
from pathlib import Path

import torch
from PIL import Image

from .data import END, START, transform


@torch.no_grad()
def caption_image(encoder, decoder, image, idx2word, maxlen=22):
    encoder.eval(), decoder.eval()
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    features = encoder(transform(image).unsqueeze(0))

    h, c = decoder.init_state(features)
    token = torch.tensor([START])
    words, alphas = [], []
    for _ in range(maxlen):
        out, alpha, h, c = decoder.step(decoder.embedding(token), features, h, c)
        token = out.argmax(1)
        if token.item() == END:
            break
        words.append(idx2word[token.item()])
        alphas.append(alpha.squeeze(0))
    return words, torch.stack(alphas) if alphas else torch.empty(0, 49)


@torch.no_grad()
def caption_features(decoder, features, idx2word, maxlen=22):
    """Same, but from precomputed features — used to score the test set fast."""
    decoder.eval()
    h, c = decoder.init_state(features)
    token = torch.tensor([START])
    words = []
    for _ in range(maxlen):
        out, _, h, c = decoder.step(decoder.embedding(token), features, h, c)
        token = out.argmax(1)
        if token.item() == END:
            break
        words.append(idx2word[token.item()])
    return words
