import torch

from imcap.caption import caption_features
from imcap.data import END, START, build_vocab, encode
from imcap.model import AttentionDecoder

CAPTIONS = {"a.jpg": [["a", "dog", "runs"], ["a", "dog"]], "b.jpg": [["a", "cat", "sits"]]}


def test_vocab_and_encode():
    vocab = build_vocab(CAPTIONS, ["a.jpg", "b.jpg"], min_freq=1)
    ids = encode(["a", "dog"], vocab, maxlen=6)
    assert ids[0] == START and END in ids.tolist()
    assert len(ids) == 6


def test_decoder_shapes():
    dec = AttentionDecoder(50)
    logits, alphas = dec(torch.randn(4, 49, 512), torch.randint(0, 50, (4, 10)))
    assert logits.shape == (4, 9, 50)
    assert alphas.shape == (4, 9, 49)


def test_caption_features_returns_words():
    dec = AttentionDecoder(50)
    idx2word = {i: f"w{i}" for i in range(50)}
    words = caption_features(dec, torch.randn(1, 49, 512), idx2word, maxlen=8)
    assert isinstance(words, list) and all(isinstance(w, str) for w in words)
