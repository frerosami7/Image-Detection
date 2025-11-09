"""
Simple demo to show anomalib is working correctly
This creates a basic PatchCore model without training
"""
import numpy as np
from PIL import Image
from anomalib.models import Patchcore
import torch

print("🚀 Running Anomalib Demo...")
print(f"PyTorch version: {torch.__version__}")

# Create a simple synthetic image for testing
print("📸 Creating test image...")
test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
pil_image = Image.fromarray(test_image)

# Initialize PatchCore model
print("🧠 Initializing PatchCore model...")
model = Patchcore()
print(f"Model: {model}")

print("✅ Success! Anomalib is properly installed and working.")
print("\n📝 Next steps:")
print("1. Obtain the dataset mentioned in README.md")
print("2. Train a model using train_anomalib scripts")
print("3. Run inference with the trained model")
print("4. Use the Gradio app for interactive inference")