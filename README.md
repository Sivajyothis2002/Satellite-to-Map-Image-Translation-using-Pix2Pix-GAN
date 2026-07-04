<h1 align="center">🛰️ Satellite-to-Map Image Translation using Pix2Pix GAN</h1>

<p align="center">
A Deep Learning framework for translating satellite imagery into map representations using <b>Pix2Pix Conditional GAN</b>, integrated with terrain analysis and an interactive Streamlit application.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-0.22.0-FF6F00?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge)

</p>

<p align="center">

**Deep Learning • Conditional GAN • Pix2Pix • Image-to-Image Translation • Remote Sensing • Terrain Analysis**

</p>


---

# 📖 Project Overview

Satellite imagery plays a vital role in urban planning, environmental monitoring, disaster management, and geographic information systems (GIS). However, raw satellite images often lack the semantic clarity required for efficient interpretation. Translating satellite imagery into map representations enables improved visualization and facilitates downstream geospatial analysis.

This project presents a **Pix2Pix Conditional Generative Adversarial Network (cGAN)** for **Satellite-to-Map Image Translation**. The model learns a mapping from satellite images to corresponding map images using paired training data. A custom **U-Net Generator** and **PatchGAN Discriminator** are employed to generate high-quality map images while preserving structural information from the input satellite imagery.

The trained model is integrated with a **Streamlit web application**, allowing users to upload satellite images, generate translated maps, estimate land-cover distribution, classify terrain types, and obtain environmental recommendations.

---

# 🎯 Objectives

- Translate satellite imagery into realistic map images.
- Learn pixel-level correspondences using Pix2Pix GAN.
- Preserve spatial and structural information through skip connections.
- Perform automatic terrain analysis.
- Estimate water and vegetation coverage.
- Provide environmental recommendations using generated maps.
- Deploy the trained model through an interactive Streamlit interface.

---

# ✨ Features

- 🛰️ Satellite-to-Map Image Translation
- 🤖 Pix2Pix Conditional GAN
- 🧠 Custom U-Net Generator
- 🎯 PatchGAN Discriminator
- 🌊 Water Body Detection
- 🌳 Vegetation Detection
- 🏙️ Terrain Classification
- 💡 Automated Environmental Recommendations
- 📊 Land Cover Percentage Estimation
- 🌐 Streamlit Web Application
- ⚡ GPU Acceleration using PyTorch
- 📈 Real-Time Inference

---

# 🛠️ Technology Stack

| Category | Technologies |
|-----------|--------------|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| GAN Architecture | Pix2Pix Conditional GAN |
| Generator | U-Net |
| Discriminator | PatchGAN |
| Deployment | Streamlit |
| Image Processing | Pillow, NumPy |
| Scientific Computing | SciPy |
| Visualization | Matplotlib |
| Model Training | CUDA / GPU (optional) |

---

# 📂 Repository Structure

```text
Satellite-to-Map-Image-Translation-using-Pix2Pix-GAN
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── app/
│   ├── app.py
│   ├── gui.py
│   ├── generator.py
│   ├── main.py
│   └── unet.py
│
├── notebooks/
│   └── dl-final-code.ipynb
│
├── models/
│
├── screenshots/
│   ├── architecture.png
│   ├── generated_maps.png
│   ├── recommendations.png
│   ├── streamlit_home.png
│   └── water_mask.png
│
└── testset/
```
---

# 🏗️ System Architecture

The proposed framework follows a Pix2Pix Conditional GAN pipeline that transforms satellite imagery into corresponding map representations. The generated map is further analyzed to estimate land-cover distribution and classify terrain characteristics.

<p align="center">
    <img src="screenshots/architecture.png" width="900">
</p>

The workflow consists of the following stages:

1. Satellite image preprocessing
2. Pix2Pix GAN inference
3. Map generation
4. Water and vegetation segmentation
5. Land-cover estimation
6. Terrain classification
7. Environmental recommendation generation
8. Interactive visualization through Streamlit

---

# 🧠 Pix2Pix GAN Architecture

Pix2Pix is a **Conditional Generative Adversarial Network (cGAN)** designed for paired image-to-image translation.

The architecture consists of two competing neural networks:

## Generator (U-Net)

The Generator learns a mapping from satellite images to map images.

Key characteristics:

- Encoder–Decoder architecture
- Skip Connections for preserving spatial information
- Batch Normalization
- ReLU activations
- Tanh output layer

The U-Net architecture helps retain fine-grained details while reconstructing high-quality translated images.

---

## Discriminator (PatchGAN)

Instead of classifying the entire image as real or fake, PatchGAN classifies small image patches.

Advantages:

- Captures high-frequency textures
- Produces sharper images
- Reduces computational complexity
- Encourages realistic local structures

---

# 🔄 Workflow

```text
Satellite Image
       │
       ▼
Image Preprocessing
       │
       ▼
Pix2Pix Generator (U-Net)
       │
       ▼
Generated Map
       │
       ▼
Water & Vegetation Detection
       │
       ▼
Terrain Classification
       │
       ▼
Environmental Insights
       │
       ▼
Streamlit Interface
```

---

# 📊 Dataset

The project uses paired **Satellite–Map** image datasets for supervised image-to-image translation.

Each sample contains:

- Satellite Image
- Corresponding Map Image

### Image Size

```
256 × 256 RGB
```

### Preprocessing

- Resize
- Tensor Conversion
- Normalization
- Data Augmentation (during training)

---

# 📥 Pre-trained Model

The trained Pix2Pix Generator is **not included** in this repository because of GitHub's file size limitations.

Download the pretrained model from:

**📁 Google Drive**

https://drive.google.com/file/d/1ptn_Dy8TKhnE_dbeGTuarlFgPALXfbKk/view?usp=sharing

After downloading, place the model inside:

```text
models/
└── best_generator_by_ssim.pth
```

If required, update the model path in:

```text
app/app.py
```

---

# ⚙️ Installation

## Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Satellite-to-Map-Image-Translation-using-Pix2Pix-GAN.git
```

Move into the project directory

```bash
cd Satellite-to-Map-Image-Translation-using-Pix2Pix-GAN
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Running the Project

## 1️⃣ Training

Open the notebook

```text
notebooks/dl-final-code.ipynb
```

Run all cells to:

- Load Dataset
- Train Pix2Pix GAN
- Save Best Generator
- Evaluate Results

---

## 2️⃣ Streamlit Application

Navigate to the app folder

```bash
cd app
```

Launch the application

```bash
streamlit run app.py
```

The application will automatically open in your browser.

---

# 💻 Streamlit Interface

The deployed application allows users to:

- Upload a satellite image
- Generate the translated map
- Estimate water coverage
- Estimate vegetation coverage
- Detect terrain type
- Display environmental insights
- Visualize generated outputs

---

# 📁 Project Components

| File | Description |
|------|-------------|
| app.py | Main Streamlit application |
| gui.py | Graphical interface utilities |
| generator.py | Pix2Pix Generator implementation |
| unet.py | U-Net architecture |
| main.py | Model inference/training utilities |
| dl-final-code.ipynb | Complete training notebook |

---

# 📸 Results and Demonstration

The proposed Pix2Pix GAN successfully translates satellite imagery into structured map representations while preserving roads, buildings, water bodies, and vegetation. The generated maps are further analyzed to estimate land-cover distribution and provide terrain-specific environmental insights.

---

# 🌍 Interactive Streamlit Application

The project is deployed as an interactive Streamlit application named **EarthScope: Satellite Terrain Analyzer**.

<p align="center">
<img src="screenshots/streamlit_home.png" width="100%">
</p>

The application enables users to:

- 📤 Upload satellite images
- 🛰️ Generate map translations using the trained Pix2Pix GAN
- 🌊 Estimate water body coverage
- 🌳 Estimate vegetation coverage
- 🏙️ Estimate urban area coverage
- 🌍 Classify terrain type
- 💡 Generate environmental recommendations

The interface provides an end-to-end workflow, allowing users to visualize generated maps and terrain analytics in real time through an intuitive web interface.

---

# 🗺️ Satellite-to-Map Translation Results

The following examples compare the **input satellite image**, **ground truth map**, and the **generated map** produced by the trained Pix2Pix model.

<p align="center">
<img src="screenshots/stitched_generated_maps_vertical.png" width="100%">
</p>

### Observations

- Road networks are accurately reconstructed.
- Urban blocks closely resemble the reference maps.
- Coastlines and water boundaries are preserved.
- Major structural features remain consistent across predictions.
- Generated outputs demonstrate realistic map synthesis while maintaining spatial continuity.

These qualitative results illustrate the capability of Pix2Pix GAN to learn the mapping between satellite imagery and cartographic representations.

---

# 🌊 Water Mask Evaluation

To evaluate terrain understanding, water regions are extracted from both the ground truth maps and the generated maps using color-based segmentation.

<p align="center">
<img src="screenshots/water%20mask.png" width="100%">
</p>

The comparison includes:

- Input satellite image
- Ground truth map
- Generated map
- Ground truth water mask
- Predicted water mask

### Analysis

The generated water mask closely follows the coastline observed in the reference map.

For the illustrated example:

- Ground Truth Water Coverage: **76.58%**
- Generated Water Coverage: **77.69%**

The close agreement between the two measurements demonstrates that the generated map preserves important hydrological structures and supports reliable land-cover estimation.

---

# 🌍 Terrain Analysis and Environmental Recommendations

The generated maps are further processed to estimate terrain characteristics and provide context-aware environmental insights.

<p align="center">
<img src="screenshots/streamlit-ui%20recommendations.png" width="100%">
</p>

The application estimates:

- 🌊 Water Coverage
- 🌳 Vegetation Coverage
- 🏙️ Urban Coverage
- 🌍 Terrain Classification

Based on these measurements, the system automatically generates recommendations related to:

- Water conservation
- Urban planning
- Flood preparedness
- Vegetation management
- Environmental sustainability

For the example shown above, the analyzed scene is classified as a **Highly Urbanized Area**, indicating dominant built-up regions with negligible vegetation and water coverage. The system therefore recommends sustainable water management practices and monitoring of urban heat island effects.

---

# 📊 Overall Outcomes

The developed framework successfully integrates:

- Pix2Pix Conditional GAN for image translation
- U-Net Generator
- PatchGAN Discriminator
- Automatic terrain classification
- Water body estimation
- Land-cover analysis
- Environmental recommendation engine
- Interactive Streamlit deployment

The project demonstrates how deep learning-based image translation can be extended beyond visual synthesis to support practical environmental interpretation and decision-making.

---

# 📈 Project Highlights

- Pix2Pix Conditional GAN implementation
- Custom U-Net Generator
- PatchGAN Discriminator
- End-to-end satellite-to-map translation
- Interactive Streamlit deployment
- Automatic terrain analysis
- Water and vegetation estimation
- Environmental recommendation system
- GPU-compatible implementation using PyTorch

---

# 🚀 Future Enhancements

Potential improvements include:

- Integration of attention-based GAN architectures
- Multi-scale feature extraction
- Higher-resolution image generation
- Real-time satellite image streaming
- Cloud deployment
- Support for multispectral satellite imagery
- Quantitative evaluation using additional metrics
- Integration with GIS platforms

---

# 📚 References

1. Isola, P., Zhu, J. Y., Zhou, T., & Efros, A. A. (2017). *Image-to-Image Translation with Conditional Adversarial Networks (Pix2Pix).*

2. Goodfellow, I., et al. *Generative Adversarial Networks.*

3. PyTorch Documentation

4. Streamlit Documentation

---

# 👨‍💻 Author

**Siva Jyothis**

M.Tech in Data Science  
Amrita Vishwa Vidyapeetham, Bengaluru

📧 Email: *shivjyothisd14@gmail.com*

🔗 GitHub: https://github.com/Sivajyothis2002

---

# 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository
2. Create a new branch

```bash
git checkout -b feature-name
```

3. Commit your changes

```bash
git commit -m "Add new feature"
```

4. Push to GitHub

```bash
git push origin feature-name
```

5. Create a Pull Request

---

# ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.

It helps others discover the project and supports future improvements.

---

# 📄 License

This project is licensed under the MIT License.

See the `LICENSE` file for details.

---

<p align="center">

### ⭐ Thank you for visiting this repository!

*Satellite-to-Map Image Translation using Pix2Pix GAN*

</p>