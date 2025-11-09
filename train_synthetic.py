"""
Train PatchCore model on synthetic dataset
Modified from original to work with our generated synthetic dataset
"""
import sys
from pathlib import Path
import torch
from anomalib.models import Patchcore
from anomalib.data.image.folder import Folder
from anomalib.engine import Engine
import argparse

def train_on_synthetic_data():
    """Train PatchCore model on synthetic dataset"""
    
    print("🚀 Training PatchCore on Synthetic Dataset")
    print("=" * 50)
    
    # Dataset configuration
    dataset_root = "synthetic_data"
    
    # Verify dataset exists
    if not Path(dataset_root).exists():
        print("❌ Synthetic dataset not found. Run generate_synthetic_dataset.py first.")
        return
    
    print(f"📁 Dataset root: {dataset_root}")
    
    # Create data module for folder-based dataset
    datamodule = Folder(
        name="synthetic_anomaly_dataset",
        root=dataset_root,
        normal_dir="normal",
        abnormal_dir="anomalous",
        task="classification",  # or "segmentation"
        image_size=(256, 256),
        train_batch_size=8,
        eval_batch_size=8,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues on Windows
    )
    
    print("✅ Data module created")
    
    # Create PatchCore model
    model = Patchcore(
        backbone="resnet18",  # Lighter backbone for quick training
        layers=["layer2", "layer3"],
    )
    
    print("🧠 PatchCore model initialized")
    
    # Create engine (replaces Trainer in newer versions)
    engine = Engine(
        task="classification",
        image_metrics=["AUROC", "F1Score"],
        pixel_metrics=[],  # No pixel metrics for classification
        accelerator="cpu",  # Use CPU
        devices=1,
        max_epochs=1,  # Quick training for demo
        log_every_n_steps=10,
        check_val_every_n_epoch=1,
    )
    
    print("⚙️ Training engine configured")
    
    # Train the model
    print("\n🎯 Starting training...")
    try:
        engine.fit(
            model=model,
            datamodule=datamodule,
        )
        print("✅ Training completed successfully!")
        
        # Test the model
        print("\n🔍 Testing model...")
        test_results = engine.test(
            model=model,
            datamodule=datamodule,
        )
        
        print("📊 Test Results:")
        for key, value in test_results[0].items():
            if isinstance(value, torch.Tensor):
                print(f"   {key}: {value.item():.4f}")
            else:
                print(f"   {key}: {value}")
        
        # Save the model
        model_path = "trained_patchcore_synthetic.ckpt"
        torch.save(model.state_dict(), model_path)
        print(f"💾 Model saved as: {model_path}")
        
        return model_path
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        print("💡 This might be due to missing dependencies or dataset structure issues")
        return None

if __name__ == "__main__":
    model_path = train_on_synthetic_data()
    
    if model_path:
        print(f"\n🎉 Success! Model trained and saved.")
        print(f"📝 Next steps:")
        print(f"   1. Use the model for inference: python inference_synthetic.py --model_path {model_path}")
        print(f"   2. Check the test results above for model performance")
    else:
        print(f"\n❌ Training failed. Check the error messages above.")