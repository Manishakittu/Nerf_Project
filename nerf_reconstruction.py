import os
import imageio
import numpy as np
import matplotlib.pyplot as plt

# Dataset path (place your images here)
dataset_path = "./data/nerf_images"

# Load images
image_filenames = sorted(os.listdir(dataset_path))
images = [imageio.imread(os.path.join(dataset_path, fname)) for fname in image_filenames]

# Normalize images
processed_images = [img / 255.0 for img in images]

# Display sample images
fig, axes = plt.subplots(1, len(processed_images[:4]), figsize=(12, 4))
for i, img in enumerate(processed_images[:4]):
    axes[i].imshow(img)
    axes[i].axis("off")
plt.show()
import torch
import torch.nn as nn
import torch.optim as optim

class NeRF(nn.Module):
    def __init__(self):
        super(NeRF, self).__init__()
        self.fc1 = nn.Linear(3, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 4)  # RGB + density
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x))  # Normalize output
        return x

# Initialize model
model = NeRF()
# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Synthetic training data (replace with real dataset later)
num_samples = 1000
train_data = torch.rand(num_samples, 3) * 2 - 1  # 3D coords in [-1,1]
train_labels = torch.rand(num_samples, 4)        # RGB + density

# Training loop
epochs = 50
for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(train_data)
    loss = criterion(outputs, train_labels)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")
    import open3d as o3d

# Generate novel views
test_points = torch.rand(1000, 3) * 2 - 1
predicted_values = model(test_points).detach().numpy()

# Create point cloud
point_cloud = o3d.geometry.PointCloud()
point_cloud.points = o3d.utility.Vector3dVector(test_points.numpy())

# Visualize
o3d.visualization.draw_geometries([point_cloud])
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def compute_psnr(image1, image2):
    return psnr(image1, image2, data_range=1.0)

def compute_ssim(image1, image2):
    return ssim(image1, image2, data_range=1.0, multichannel=True)

# Example evaluation (replace with actual predicted vs ground truth)
ground_truth_image = processed_images[0]
predicted_image = processed_images[1]

psnr_value = compute_psnr(ground_truth_image, predicted_image)
ssim_value = compute_ssim(ground_truth_image, predicted_image)

print(f"PSNR: {psnr_value:.2f}")
print(f"SSIM: {ssim_value:.4f}")