"""Describe a photo out loud — run with: streamlit run app.py"""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import torch

from imcap.caption import caption_image
from imcap.model import AttentionDecoder, Encoder
from imcap.viz import attention_overlay

REPO = Path(__file__).resolve().parent
st.set_page_config(page_title="Assistive Captioning", page_icon="🖼️", layout="centered")


@st.cache_resource
def load():
    ckpt = torch.load(REPO / "models" / "decoder.pt", map_location="cpu")
    decoder = AttentionDecoder(len(ckpt["vocab"]))
    decoder.load_state_dict(ckpt["state_dict"])
    idx2word = {i: w for w, i in ckpt["vocab"].items()}
    return Encoder().eval(), decoder.eval(), idx2word


encoder, decoder, idx2word = load()

st.title("🖼️ Assistive Captioning")
st.caption("Upload a photo and the model describes it — then reads it aloud. "
           "The heatmaps show which part of the image it looked at for each word.")

upload = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
if upload:
    from PIL import Image
    image = Image.open(upload).convert("RGB")
    words, alphas = caption_image(encoder, decoder, image, idx2word)
    caption = " ".join(words)

    st.image(image, width="stretch")
    st.subheader(caption.capitalize())
    components.html(
        f"<script>speechSynthesis.speak(new SpeechSynthesisUtterance({json.dumps(caption)}))</script>",
        height=0,
    )
    attention_overlay(image, words, alphas, REPO / "figures" / "_app.png")
    with st.expander("Where the model looked"):
        st.image(str(REPO / "figures" / "_app.png"), width="stretch")
