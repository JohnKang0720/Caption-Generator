# 🖼️ Assistive Captioning

An image-captioning model that describes a photo in a sentence, shows **which part of
the image it looked at for each word**, and reads the caption aloud — aimed at
describing scenes for people who can't see them.

**▶ [Live demo](https://johnkang0720.github.io/Caption-Generator/)** — a gallery of captions with attention maps and text-to-speech.

---

## What I trained

This is a **Show, Attend and Tell** model. A frozen ResNet encoder turns an image into a
7×7 grid of features; an **attention LSTM decoder — the part I actually train** — reads
that grid and, at every word, decides where to look. My earlier VGG16 + BiLSTM captioner
was the starting point; this replaces the fixed image vector with attention over regions,
which is what makes the heatmaps possible.

Only the decoder and its attention are trained; the CNN stays frozen (standard transfer
learning). Trained on **Flickr8k** (8k images, 5 captions each).

## The attention is the point

For each generated word, the decoder produces a distribution over the 49 image regions —
so you can watch it move: "dog" lights up the dog, "grass" the background.

![Attention example](figures/attention.png)

## Results

Greedy decoding on the Flickr8k test split:

| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 |
|---|---|---|---|
| 0.579 | 0.404 | 0.273 | 0.182 |

For reference, the original Show, Attend and Tell paper reports BLEU-4 ≈ 0.21 on Flickr8k
with a heavier CNN and beam search; this uses ResNet-18 and greedy decoding.

## Run it

```bash
pip install -r requirements.txt
python scripts/prepare_features.py   # download-free once data/ is populated; caches CNN features
python scripts/train.py              # trains the decoder, scores BLEU, exports the demo
streamlit run app.py                 # upload a photo → caption + attention + speech
pytest -q
```

Flickr8k isn't redistributable, so it isn't in the repo. Grab it once:

```bash
curl -L -o data/i.zip https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_Dataset.zip
curl -L -o data/t.zip https://github.com/jbrownlee/Datasets/releases/download/Flickr8k/Flickr8k_text.zip
cd data && unzip -q i.zip && unzip -q t.zip -d text && cd ..
```

## Layout

```
imcap/
  model.py     # frozen ResNet encoder + attention LSTM decoder
  caption.py   # greedy generation, returning per-word attention
  data.py      # Flickr8k captions, vocab, image transform
  viz.py       # the attention-overlay figure
scripts/       # prepare_features.py · train.py
app.py · docs/ · tests/
```
