"""The signature figure: each generated word with the region it looked at."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def attention_overlay(image, words, alphas, path, cols=5):
    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    image = image.resize((224, 224))

    n = len(words) + 1
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.3))
    axes = np.atleast_1d(axes).flatten()

    axes[0].imshow(image)
    axes[0].set_title("input", fontsize=10, color="#333")
    for ax, word, alpha in zip(axes[1:], words, alphas):
        heat = alpha.reshape(7, 7).numpy()
        heat = Image.fromarray((heat / heat.max() * 255).astype("uint8")).resize((224, 224), Image.BICUBIC)
        ax.imshow(image)
        ax.imshow(heat, cmap="jet", alpha=0.45)
        ax.set_title(word, fontsize=11)
    for ax in axes:
        ax.axis("off")

    fig.suptitle('"' + " ".join(words) + '"', fontsize=13, y=1.0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
