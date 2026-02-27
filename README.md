# Nerf_Project
This project implements Neural Radiance Fields (NeRF) for 3D scene reconstruction using Python and PyTorch. It loads multi‑view images, trains a neural model to learn scene geometry and appearance, synthesizes novel views, visualizes point clouds, and evaluates quality with PSNR and SSIM.
Here’s a README.md file you can include in your GitHub repo. It explains your NeRF project clearly, step by step, and is suitable for submission:

# Neural Radiance Fields (NeRF) for 3D Scene Reconstruction

## 📌 Project Overview
This project implements a simplified version of **Neural Radiance Fields (NeRF)** using Python and PyTorch. NeRF is a generative model that reconstructs 3D scenes from 2D images captured at multiple viewpoints. The model learns scene geometry and appearance, enabling the synthesis of novel views and visualization of reconstructed environments.

---

## 🎯 Objectives
- Implement a NeRF model for 3D scene reconstruction.
- Train the model using multi-view images.
- Generate novel views from the trained NeRF.
- Visualize the reconstructed scene as a point cloud.
- Evaluate performance using **PSNR** and **SSIM** metrics.
- Push all work to GitHub and record a walkthrough video.

---

## 🛠 Tools & Libraries
- **VS Code** – Development environment  
- **Python** – Core programming language  
- **PyTorch** – Deep learning framework  
- **NumPy, Matplotlib** – Data handling & visualization  
- **Open3D** – 3D visualization and rendering  
- **imageio** – Image loading and preprocessing  
- **scikit-image** – Evaluation metrics (PSNR, SSIM)  
- **GitHub Copilot** – AI-assisted coding and debugging  
- **GitHub** – Version control and submission  

---

## 📂 Project Structure


NeRF_Project/ │── data/nerf_images/        # Dataset of multi-view images │── nerf_reconstruction.py   # Main Python script │── README.md                # Project documentation │── .venv/                   # Virtual environment

---

## 🚀 Setup Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/NeRF_Project.git
   cd NeRF_Project


- Create and activate a virtual environment:
python -m venv .venv
.\.venv\Scripts\activate
- Install dependencies:
python -m pip install torch torchvision numpy matplotlib open3d imageio scikit-image
🧩 Workflow- Load and preprocess images – Normalize and visualize dataset samples.
- Define NeRF model – A simple feedforward network mapping 3D coordinates → RGB + density.
- Train model – Optimize using synthetic or real dataset.
- Synthesize novel views – Generate unseen perspectives.
- Visualize point cloud – Render reconstructed scene with Open3D.
- Evaluate performance – Compute PSNR and SSIM for quality assessment.
📊 Evaluation Metrics- PSNR (Peak Signal-to-Noise Ratio): Measures reconstruction fidelity.
- SSIM (Structural Similarity Index): Evaluates perceptual similarity.
🎥 Submission- Push all code and documentation to GitHub.
- Export repository as .zip.
- Record a video walkthrough demonstrating:
- Dataset loading
- Model training
- Novel view synthesis
- Visualization and evaluation
