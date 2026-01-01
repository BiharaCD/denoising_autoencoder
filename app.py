import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# --------------------------
# Load trained model
# --------------------------
model = load_model("denoising_autoencoder.h5")  # use your HDF5 model

st.set_page_config(page_title="Denoising Autoencoder Demo", layout="wide")
st.title("Denoising Autoencoder Demo")
st.write("Upload a colored image to see how the autoencoder removes noise.")

# --------------------------
# File uploader
# --------------------------
uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # --------------------------
    # Load and preprocess image
    # --------------------------
    img = Image.open(uploaded_file).convert("RGB")  # keep color channels
    img = img.resize((64, 64))  # adjust to your trained model size
    img_array = img_to_array(img) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension

    # --------------------------
    # Add noise
    # --------------------------
    noise_factor = st.slider("Noise level", 0.0, 1.0, 0.3)
    noisy_img = img_array + noise_factor * np.random.normal(
        loc=0.0, scale=1.0, size=img_array.shape
    )
    noisy_img = np.clip(noisy_img, 0.0, 1.0)

    # --------------------------
    # Predict denoised image
    # --------------------------
    denoised_img = model.predict(noisy_img)

    # --------------------------
    # Display images side by side
    # --------------------------
    st.subheader("Results")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.image(img_array[0], caption="Original Image", use_column_width=True)

    with col2:
        st.image(noisy_img[0], caption="Noisy Image", use_column_width=True)

    with col3:
        st.image(denoised_img[0], caption="Denoised Image", use_column_width=True)
