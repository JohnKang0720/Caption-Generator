"""Train the attention decoder on cached features, score BLEU, export the demo."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

from imcap import data
from imcap.caption import caption_features, caption_image
from imcap.data import PAD, images_dir
from imcap.model import AttentionDecoder, Encoder
from imcap.viz import attention_overlay

REPO = Path(__file__).resolve().parent.parent
MODELS, FIG, DOCS = REPO / "models", REPO / "figures", REPO / "docs"
EPOCHS, BATCH = 10, 64


def batches(features, pairs, rng):
    rng.shuffle(pairs)
    for s in range(0, len(pairs), BATCH):
        chunk = pairs[s:s + BATCH]
        idx = torch.tensor([i for i, _ in chunk])
        caps = torch.stack([c for _, c in chunk])
        yield features[idx].float(), caps


def main():
    captions = data.load_captions()
    train_imgs, test_imgs = data.split_images("train"), data.split_images("test")
    vocab = data.build_vocab(captions, train_imgs)
    idx2word = {i: w for w, i in vocab.items()}
    print(f"{len(train_imgs)} train images · {len(test_imgs)} test · vocab {len(vocab)}")

    cache = torch.load(data.DATA / "features.pt")
    names = [n for n in train_imgs if n in cache]
    row = {n: i for i, n in enumerate(names)}
    features = torch.stack([cache[n] for n in names])
    pairs = [(row[n], data.encode(cap, vocab)) for n in names for cap in captions[n]]

    decoder = AttentionDecoder(len(vocab))
    opt = torch.optim.Adam(decoder.parameters(), lr=4e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
    rng = np.random.default_rng(0)

    for epoch in range(EPOCHS):
        decoder.train()
        total = 0.0
        for feats, caps in batches(features, pairs, rng):
            logits, alphas = decoder(feats, caps)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), caps[:, 1:].reshape(-1))
            loss = loss + ((1 - alphas.sum(1)) ** 2).mean()   # encourage looking everywhere
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {total / (len(pairs) // BATCH):.3f}")

    MODELS.mkdir(exist_ok=True)
    torch.save({"state_dict": decoder.state_dict(), "vocab": vocab}, MODELS / "decoder.pt")

    bleu = evaluate(decoder, cache, captions, test_imgs, idx2word)
    (MODELS / "metrics.json").write_text(json.dumps(bleu, indent=2))
    export_demo(decoder, captions, test_imgs, idx2word)


def evaluate(decoder, cache, captions, test_imgs, idx2word):
    refs, hyps = [], []
    for name in test_imgs:
        if name not in cache:
            continue
        hyps.append(caption_features(decoder, cache[name].float().unsqueeze(0), idx2word))
        refs.append(captions[name])
    smooth = SmoothingFunction().method1
    bleu = {f"BLEU-{n}": corpus_bleu(refs, hyps, weights=tuple([1 / n] * n), smoothing_function=smooth)
            for n in (1, 2, 3, 4)}
    print("  " + "  ".join(f"{k} {v:.3f}" for k, v in bleu.items()))
    return bleu


def export_demo(decoder, captions, test_imgs, idx2word, n=12):
    encoder = Encoder()
    (DOCS / "images").mkdir(parents=True, exist_ok=True)
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    gallery = []
    for name in test_imgs:
        if len(gallery) >= n:
            break
        path = images_dir() / name
        words, alphas = caption_image(encoder, decoder, path, idx2word)
        clean = "<unk>" not in words and all(words[i] != words[i + 1] for i in range(len(words) - 1))
        if not (5 <= len(words) <= 14 and clean):
            continue
        attention_overlay(path, words, alphas, DOCS / "figures" / f"{name}.png")
        shutil.copy(path, DOCS / "images" / name)
        gallery.append({"image": name, "caption": " ".join(words)})
    shutil.copy(DOCS / "figures" / f"{test_imgs[0]}.png", FIG / "attention.png")
    (DOCS / "data.json").write_text(json.dumps(gallery, indent=2))
    print(f"Exported {len(gallery)} demo examples -> docs/")


if __name__ == "__main__":
    main()
