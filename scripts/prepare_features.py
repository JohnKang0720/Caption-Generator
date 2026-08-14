"""Run the frozen CNN over every image once and cache the 7x7 features."""
import torch
from PIL import Image

from imcap.data import DATA, images_dir, transform
from imcap.model import Encoder


def main():
    encoder = Encoder().eval()
    names = sorted(p.name for p in images_dir().glob("*.jpg"))
    features, batch, batch_names = {}, [], []

    for i, name in enumerate(names):
        batch.append(transform(Image.open(images_dir() / name).convert("RGB")))
        batch_names.append(name)
        if len(batch) == 64 or i == len(names) - 1:
            with torch.no_grad():
                out = encoder(torch.stack(batch))
            for n, f in zip(batch_names, out):
                features[n] = f.half()
            batch, batch_names = [], []
            print(f"  {i + 1}/{len(names)} images", end="\r")

    torch.save(features, DATA / "features.pt")
    print(f"\nCached features for {len(features):,} images -> data/features.pt")


if __name__ == "__main__":
    main()
