import streamlit as st
import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
from unet import UNet
from scipy.ndimage import binary_opening
from io import BytesIO
from app1 import create_water_mask, create_vegetation_mask, adjust_percentages_for_zero_water, classify_composite_terrain, water_insight_recommendation
import streamlit as st
import streamlit as st

import streamlit as st

st.set_page_config(layout="wide", page_title="Terrain Analyzer AI", page_icon="🌍")

# Inject full CSS + HTML for marquee
st.markdown("""
<style>
/* Full-page background */
.stApp {
    background: url('https://www.lyntia.com/wp-content/uploads/2024/08/spacecraft-orbiting-planet-earth-global-communications-generated-by-ai-1-1-1.jpg') no-repeat center center fixed;
    background-size: cover;
    background-color: #1e1e1e;
    margin: 0 !important;
    padding: 0 !important;
}

/* FULL-WIDTH Marquee Banner */
.marquee-wrapper {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 50px;
    background-color: rgba(255, 255, 255, 0.95);
    overflow: hidden;
    z-index: 9999;
    display: flex;
    align-items: center;
    box-shadow: 0 2px 5px rgba(0,0,0,0.3);
}

.marquee-text {
    font-family: 'Segoe UI', sans-serif;
    font-size: 18px;
    color: #003366;
    white-space: nowrap;
    display: inline-block;
    animation: scroll-left 30s linear infinite;
    position: relative;
}

@keyframes scroll-left {
    0% {
        transform: translateX(100%);
    }
    100% {
        transform: translateX(-100%);
    }
}

/* Title and Subheader */
.title {
    margin-top: 80px;
    text-align: center;
    font-size: 80px;
    color: #E0FFFF;
    font-family: 'Montserrat', sans-serif;
    font-weight: bold;
}

.subheader {
    text-align: center;
    font-size: 22px;
    color: #E0FFFF;
    font-family: 'Verdana', sans-serif;
    margin-top: 5px;
    margin-bottom: 200px;
}
</style>

<!-- Marquee HTML -->
<div class="marquee-wrapper">
    <div class="marquee-text">
        Analyze satellite images, classify terrain, and generate water insights. Detect vegetation cover and water bodies. Understand terrain classes using deep learning. Upload your image to begin! 🌍 🛰️
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>
@keyframes slideInLeft {
  0% {
    opacity: 0;
    transform: translateX(-100%);
  }
  100% {
    opacity: 1;
    transform: translateX(0);
  }
}
@keyframes slideInRight {
  0% {
    opacity: 0;
    transform: translateX(100%);
  }
  100% {
    opacity: 1;
    transform: translateX(0);
  }
}

.title {
    margin-top: 80px;
    text-align: center;
    font-size: 80px;
    color: #E0FFFF;
    font-family: 'Montserrat', sans-serif;
    font-weight: bold;
    opacity: 0;
    animation: slideInLeft 1.5s ease-out forwards;
}

.subheader {
    text-align: center;
    font-size: 22px;
    color: #E0FFFF;
    font-family: 'Verdana', sans-serif;
    margin-top: 5px;
    margin-bottom: 180px;
    opacity: 0;
    animation: slideInRight 1.5s ease-out forwards;
}
</style>
""", unsafe_allow_html=True)



# Main UI content
st.markdown('<div class="title"> EarthScope: Satellite Terrain Analyzer</div>', unsafe_allow_html=True)
# st.markdown('<div class="subheader">Upload your satellite image to begin terrain analysis</div>', unsafe_allow_html=True)

# Add scrolling text below subheader
# Subheader
st.markdown('<div class="subheader">Upload. Analyze. Discover the Landscape</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload a satellite image", type=["jpg", "png", "jpeg"])



# Add scrolling text at the bottom of the page
st.markdown("""
<style>
/* Full-width Marquee Banner at the Bottom */
.scrolling-text-container {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%; /* Full screen width */
    height: 50px;  /* Height of the scrolling bar */
    background-color: rgba(0, 51, 102, 0.8); /* Darker Earth blue with transparency */
    overflow: hidden;
    box-shadow: 0 -2px 5px rgba(0,0,0,0.2);
    text-align: center;
    padding: 10px 0;
}

.scrolling-text {
    display: inline-block;
    animation: scroll-horizontal 30s linear infinite;
    color: #ffffff; /* White text for contrast */
    font-size: 18px;
    font-family: 'Segoe UI', sans-serif;
    white-space: nowrap;
}

@keyframes scroll-horizontal {
    0% {
        transform: translateX(100%);
    }
    100% {
        transform: translateX(-100%);
    }
}
</style>

<div class="scrolling-text-container">
    <div class="scrolling-text">
        Analyze satellite images, classify terrain, and generate water insights. Detect vegetation cover and water bodies. Understand terrain classes using deep learning. Upload your image to begin! 🌍 🛰️
    </div>
</div>
""", unsafe_allow_html=True)





if uploaded_file:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("🖼️ Original Image")
        input_image = Image.open(uploaded_file).convert("RGB")
        input_image = input_image.resize((512, 256))  # Resize for consistency with model training

        # Crop the image for Pix2Pix input-output pairs (left part for input, right part for target)
        x_pil = input_image.crop((0, 0, 256, 256))  # Left part as input
        y_pil = input_image.crop((256, 0, 512, 256))  # Right part as target
        st.image(input_image, caption="Uploaded Image", use_container_width=True)

    with col2:
        with st.spinner("Generating output..."):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint_path = r"E:\Amrita Vishwa Vidyapeetham\sem 2\Deep learning\project\NEW_PROJECT\dl final\Satellite-to-Map-Image-Translation-using-Pix2Pix-GAN\models\best_generator_by_ssim (2).pth"
            checkpoint = torch.load(checkpoint_path, map_location=device)

            # Load the trained generator model
            gen = UNet().to(device)
            gen.load_state_dict(checkpoint)
            gen.eval()

            # Define image transformation
            transform = T.Compose([
                T.Resize((256, 256)),
                T.ToTensor()
            ])

            # Preprocess input image for model
            x = transform(x_pil).unsqueeze(0).to(device)

            # Generate the output (fake image)
            with torch.no_grad():
                y_fake = gen(x).clamp(0, 1)
            y_fake_np = y_fake.squeeze().cpu().numpy()
            y_fake_np = np.transpose(y_fake_np, (1, 2, 0))  # Convert to HWC format
            y_fake_np = (y_fake_np * 255).astype(np.uint8)  # Rescale to [0, 255]

            # Convert to PIL for display
            result_image = Image.fromarray(y_fake_np)

        st.subheader("🧠 Translated Terrain Map")
        st.image(result_image, caption="Predicted Map", use_container_width=True)

        # Convert output to numpy for further analysis
        image_np = np.array(result_image)

        # Water mask and percentage
        water_mask, water_percentage_gt = create_water_mask(np.array(y_pil))  # Ground truth
        water_mask_gen, water_percentage_gen = create_water_mask(image_np)    # Generated

        veg_mask, vegetation_percentage_gt = create_vegetation_mask(np.array(y_pil))  # Ground truth
        veg_mask_gen, vegetation_percentage_gen = create_vegetation_mask(image_np)    # Generated

        # Adjust land cover percentages
        percentages_gt = adjust_percentages_for_zero_water(water_percentage_gt, vegetation_percentage_gt)
        percentages_gen = adjust_percentages_for_zero_water(water_percentage_gen, vegetation_percentage_gen)

        # Display results
        st.markdown(f"**🌊 Water Coverage:** `{water_percentage_gt:.2f}%`")
        st.markdown(f"**🌱 Vegetation Coverage:** `{vegetation_percentage_gt:.2f}%`")
        st.markdown(f"**🏙️ Urban Coverage:** `{100 - water_percentage_gt - vegetation_percentage_gt:.2f}%`")

        # Terrain Classification
        terrain_type_gt = classify_composite_terrain(percentages_gt)
        

        st.success(f"### Terrain Type: {terrain_type_gt}")

# Now the expander
        recs = water_insight_recommendation(terrain_type_gt, water_percentage_gen)
        with st.expander("💡 Water Management Insights", expanded=True):
            for r in recs:
                st.markdown(f"- {r}")


        # Display Masks
        with st.expander("🎨 View Water and Vegetation Masks"):
            mask_col1, mask_col2 = st.columns(2)
            with mask_col1:
                st.image(water_mask, caption="Water Mask", clamp=True)
            with mask_col2:
                st.image(veg_mask, caption="Vegetation Mask", clamp=True)

        st.balloons()
else:
    st.info("Upload a satellite image to begin analysis.")
