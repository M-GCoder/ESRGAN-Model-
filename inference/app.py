import streamlit as st
import torch
import numpy as np
from PIL import Image
import cv2
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from models.generator import Generator

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Image Super Resolution (GAN)",
    layout="wide",
    page_icon="🖼️"
)

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resourcej
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Generator(scale_factor=4)
    model.load_state_dict(
        torch.load("experiments/checkpoints/generator.pth", map_location=device)
    )
    model.eval()
    return model.to(device), device

model, device = load_model()

# -------------------------------
# Helper Functions
# -------------------------------
def preprocess(img):
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)
    return img.to(device)

def postprocess(tensor):
    img = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    return img

# -------------------------------
# UI Layout
# -------------------------------
st.title("🖼️ Image Super Resolution using GAN")
st.markdown(
    """
Enhance **low-resolution images** into **high-quality images**
using a **GAN-based Super-Resolution model**.
"""
)

uploaded_file = st.file_uploader(
    "Upload a Low-Resolution Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    lr_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Input Image")
    st.image(lr_image, use_container_width=True)

    if st.button("🚀 Enhance Image"):
        with st.spinner("Enhancing image..."):
            lr_tensor = preprocess(lr_image)
            with torch.no_grad():
                sr_tensor = model(lr_tensor)

            sr_image = postprocess(sr_tensor)

        # Display Results
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Low Resolution")
            st.image(lr_image, use_container_width=True)

        with col2:
            st.subheader("Super Resolved (GAN)")
            st.image(sr_image, use_container_width=True)

        # Download Button
        sr_pil = Image.fromarray(sr_image)
        st.download_button(
            label="⬇️ Download Enhanced Image",
            data=sr_pil.tobytes(),
            file_name="super_resolved.png",
            mime="image/png"
        )

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.markdown(
    "🔬 **Super Resolution using GAN | Research Project**"
)