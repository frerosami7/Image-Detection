"""
Synthetic Dataset Generator for Image Anomaly Detection
Creates a dataset similar to the Lego block scenario with normal and anomalous images
"""
import os
import numpy as np
import cv2
from PIL import Image, ImageDraw
import random
from pathlib import Path

def create_synthetic_dataset():
    """Create a synthetic dataset for anomaly detection"""
    
    # Create dataset structure
    dataset_root = "synthetic_data"
    categories = ["normal", "anomalous"]
    
    for category in categories:
        train_path = Path(dataset_root) / category / "train"
        test_path = Path(dataset_root) / category / "test"
        train_path.mkdir(parents=True, exist_ok=True)
        test_path.mkdir(parents=True, exist_ok=True)
    
    print("🎨 Creating synthetic dataset for anomaly detection...")
    
    # Generate normal images (regular patterns)
    print("📸 Generating normal images...")
    for i in range(100):  # 100 normal training images
        img = create_normal_image()
        cv2.imwrite(f"{dataset_root}/normal/train/normal_{i:04d}.jpg", img)
    
    for i in range(20):  # 20 normal test images
        img = create_normal_image()
        cv2.imwrite(f"{dataset_root}/normal/test/normal_{i:04d}.jpg", img)
    
    # Generate anomalous images (irregular patterns)
    print("🚨 Generating anomalous images...")
    for i in range(30):  # 30 anomalous test images
        img = create_anomalous_image()
        cv2.imwrite(f"{dataset_root}/anomalous/test/anomaly_{i:04d}.jpg", img)
    
    print(f"✅ Dataset created in '{dataset_root}' folder")
    print(f"   - Normal training: 100 images")
    print(f"   - Normal testing: 20 images") 
    print(f"   - Anomalous testing: 30 images")
    
    return dataset_root

def create_normal_image():
    """Create a normal image with regular geometric patterns"""
    img = np.ones((256, 256, 3), dtype=np.uint8) * 240  # Light gray background
    
    # Add regular grid of rectangles (simulating properly positioned Lego blocks)
    colors = [(100, 150, 200), (150, 100, 200), (200, 150, 100), (100, 200, 150)]
    
    for i in range(2):  # 2x2 grid
        for j in range(2):
            x1, y1 = 50 + j * 80, 50 + i * 80
            x2, y2 = x1 + 60, y1 + 60
            color = colors[(i * 2 + j) % len(colors)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)  # Border
    
    # Add some noise for realism
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return img

def create_anomalous_image():
    """Create an anomalous image with irregular patterns"""
    img = np.ones((256, 256, 3), dtype=np.uint8) * 240  # Light gray background
    
    colors = [(100, 150, 200), (150, 100, 200), (200, 150, 100), (100, 200, 150)]
    
    # Create mostly normal pattern
    for i in range(2):
        for j in range(2):
            x1, y1 = 50 + j * 80, 50 + i * 80
            x2, y2 = x1 + 60, y1 + 60
            color = colors[(i * 2 + j) % len(colors)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    
    # Add anomalies (random variations)
    anomaly_type = random.choice(['missing_block', 'wrong_color', 'displaced_block', 'extra_element'])
    
    if anomaly_type == 'missing_block':
        # Remove one block (make it background color)
        x1, y1 = 50 + 80, 50 + 80  # Bottom right block
        x2, y2 = x1 + 60, y1 + 60
        cv2.rectangle(img, (x1, y1), (x2, y2), (240, 240, 240), -1)
    
    elif anomaly_type == 'wrong_color':
        # Change color of one block to red (anomalous)
        x1, y1 = 50, 50  # Top left block
        x2, y2 = x1 + 60, y1 + 60
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), -1)  # Red
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    
    elif anomaly_type == 'displaced_block':
        # Slightly displace one block
        x1, y1 = 50 + 80 + 15, 50 + 15  # Displaced top right block
        x2, y2 = x1 + 60, y1 + 60
        cv2.rectangle(img, (x1, y1), (x2, y2), colors[1], -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
    
    elif anomaly_type == 'extra_element':
        # Add an extra small circle (foreign object)
        cv2.circle(img, (128, 128), 15, (255, 255, 0), -1)  # Yellow circle
        cv2.circle(img, (128, 128), 15, (0, 0, 0), 2)
    
    # Add noise
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return img

if __name__ == "__main__":
    dataset_path = create_synthetic_dataset()
    print(f"\n🎯 Synthetic dataset ready for training!")
    print(f"📁 Dataset location: {dataset_path}")
    
    # Show sample images
    print("\n📋 Sample images created:")
    normal_sample = create_normal_image()
    anomaly_sample = create_anomalous_image()
    
    cv2.imwrite("sample_normal_synthetic.jpg", normal_sample)
    cv2.imwrite("sample_anomaly_synthetic.jpg", anomaly_sample)
    
    print("   - sample_normal_synthetic.jpg")
    print("   - sample_anomaly_synthetic.jpg")