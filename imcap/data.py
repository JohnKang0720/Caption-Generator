"""Flickr8k captions, vocabulary, and the image transform."""
import re
from collections import Counter
from pathlib import Path

import torch
from torchvision import transforms

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
PAD, START, END, UNK = 0, 1, 2, 3

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def images_dir():
    return next(d for d in DATA.iterdir() if d.is_dir() and any(d.glob("*.jpg")))


def load_captions():
    captions = {}
    for line in open(DATA / "text" / "Flickr8k.token.txt"):
        name, text = line.strip().split("\t")
        words = re.sub(r"[^a-z ]", "", text.lower()).split()
        captions.setdefault(name.split("#")[0], []).append(words)
    return captions


def split_images(name):
    file = DATA / "text" / f"Flickr_8k.{name}Images.txt"
    return [l.strip() for l in open(file) if l.strip()]


def build_vocab(captions, images, min_freq=5):
    counts = Counter(w for img in images for cap in captions[img] for w in cap)
    vocab = {"<pad>": PAD, "<start>": START, "<end>": END, "<unk>": UNK}
    for word, c in counts.items():
        if c >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(words, vocab, maxlen=22):
    ids = [START] + [vocab.get(w, UNK) for w in words][:maxlen - 2] + [END]
    return torch.tensor(ids + [PAD] * (maxlen - len(ids)))
