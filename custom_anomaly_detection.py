"""
Custom Anomaly Detection Demo
Simple anomaly detection using basic computer vision and machine learning techniques
"""
import os
import numpy as np
import cv2
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import joblib

class SimpleAnomalyDetector:
    """Simple anomaly detector using feature extraction and Isolation Forest"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.detector = IsolationForest(contamination=0.1, random_state=42)
        self.is_trained = False
    
    def extract_features(self, image):
        """Extract simple features from image"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        features = []
        
        # Basic statistics
        features.extend([
            np.mean(gray),
            np.std(gray),
            np.min(gray),
            np.max(gray)
        ])
        
        # Histogram features (simplified)
        hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
        features.extend(hist.flatten())
        
        # Edge features
        edges = cv2.Canny(gray, 50, 150)
        features.extend([
            np.sum(edges > 0),  # Edge pixel count
            np.mean(edges)      # Edge intensity
        ])
        
        # Texture features (using standard deviation in local windows)
        kernel = np.ones((5, 5), np.float32) / 25
        blur = cv2.filter2D(gray, -1, kernel)
        texture = np.std(gray - blur)
        features.append(texture)
        
        return np.array(features)
    
    def train(self, normal_images):
        """Train the anomaly detector on normal images"""
        print("🧠 Extracting features from training images...")
        
        features_list = []
        for img_path in normal_images:
            image = cv2.imread(str(img_path))
            if image is not None:
                features = self.extract_features(image)
                features_list.append(features)
        
        if len(features_list) == 0:
            raise ValueError("No valid training images found")
        
        # Convert to array and normalize
        X_train = np.array(features_list)
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train isolation forest
        print("🎯 Training anomaly detector...")
        self.detector.fit(X_train_scaled)
        self.is_trained = True
        
        print(f"✅ Training completed on {len(features_list)} normal images")
    
    def predict(self, image):
        """Predict if image is anomalous"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        features = self.extract_features(image)
        features_scaled = self.scaler.transform([features])
        
        # Predict (-1 for anomaly, 1 for normal)
        prediction = self.detector.predict(features_scaled)[0]
        
        # Get anomaly score
        score = self.detector.decision_function(features_scaled)[0]
        
        return {
            'is_anomaly': prediction == -1,
            'anomaly_score': -score,  # Negative because lower scores indicate anomalies
            'prediction_raw': prediction
        }
    
    def evaluate(self, test_images, labels):
        """Evaluate model performance"""
        predictions = []
        scores = []
        
        print("🔍 Evaluating on test images...")
        
        for img_path in test_images:
            image = cv2.imread(str(img_path))
            if image is not None:
                result = self.predict(image)
                predictions.append(1 if result['is_anomaly'] else 0)
                scores.append(result['anomaly_score'])
        
        # Calculate metrics
        accuracy = np.mean(np.array(predictions) == np.array(labels))
        auc = roc_auc_score(labels, scores)
        
        return {
            'accuracy': accuracy,
            'auc': auc,
            'predictions': predictions,
            'scores': scores
        }
    
    def save(self, path):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        model_data = {
            'scaler': self.scaler,
            'detector': self.detector,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, path)
        print(f"💾 Model saved to {path}")

def run_custom_anomaly_detection():
    """Run complete anomaly detection pipeline"""
    
    print("🎯 Custom Anomaly Detection Pipeline")
    print("=" * 45)
    
    # Check dataset
    dataset_root = Path("synthetic_data")
    if not dataset_root.exists():
        print("❌ Please run generate_synthetic_dataset.py first")
        return
    
    # Load dataset paths
    normal_train = list((dataset_root / "normal" / "train").glob("*.jpg"))
    normal_test = list((dataset_root / "normal" / "test").glob("*.jpg"))
    abnormal_test = list((dataset_root / "anomalous" / "test").glob("*.jpg"))
    
    print(f"📊 Dataset loaded:")
    print(f"   Training (normal): {len(normal_train)} images")
    print(f"   Test (normal): {len(normal_test)} images")
    print(f"   Test (anomalous): {len(abnormal_test)} images")
    
    # Create and train detector
    detector = SimpleAnomalyDetector()
    detector.train(normal_train)
    
    # Prepare test data
    test_images = normal_test + abnormal_test
    test_labels = [0] * len(normal_test) + [1] * len(abnormal_test)  # 0=normal, 1=anomaly
    
    # Evaluate
    results = detector.evaluate(test_images, test_labels)
    
    print(f"\n📈 Results:")
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"   AUC Score: {results['auc']:.4f}")
    
    # Save model
    os.makedirs("results_custom", exist_ok=True)
    detector.save("results_custom/custom_anomaly_detector.pkl")
    
    # Test on individual images
    print(f"\n🔍 Sample Predictions:")
    
    # Test a normal image
    if normal_test:
        normal_img = cv2.imread(str(normal_test[0]))
        normal_result = detector.predict(normal_img)
        print(f"   Normal image: Anomaly={normal_result['is_anomaly']}, Score={normal_result['anomaly_score']:.4f}")
    
    # Test an anomalous image  
    if abnormal_test:
        anomaly_img = cv2.imread(str(abnormal_test[0]))
        anomaly_result = detector.predict(anomaly_img)
        print(f"   Anomaly image: Anomaly={anomaly_result['is_anomaly']}, Score={anomaly_result['anomaly_score']:.4f}")
    
    return detector

def demonstrate_inference():
    """Demonstrate inference on our sample images"""
    print(f"\n🎨 Testing on Sample Images:")
    
    # Load our previously generated sample images
    sample_files = ["sample_normal_synthetic.jpg", "sample_anomaly_synthetic.jpg"]
    
    if not Path("results_custom/custom_anomaly_detector.pkl").exists():
        print("❌ No trained model found. Run training first.")
        return
    
    # Load trained model
    model_data = joblib.load("results_custom/custom_anomaly_detector.pkl")
    detector = SimpleAnomalyDetector()
    detector.scaler = model_data['scaler']
    detector.detector = model_data['detector'] 
    detector.is_trained = model_data['is_trained']
    
    for sample_file in sample_files:
        if Path(sample_file).exists():
            image = cv2.imread(sample_file)
            result = detector.predict(image)
            print(f"   {sample_file}: {'🚨 ANOMALY' if result['is_anomaly'] else '✅ NORMAL'} (score: {result['anomaly_score']:.4f})")

if __name__ == "__main__":
    # Run the complete pipeline
    detector = run_custom_anomaly_detection()
    
    if detector:
        demonstrate_inference()
        
        print(f"\n🎉 SUCCESS! Custom Anomaly Detection Complete!")
        print(f"\n📋 What we accomplished:")
        print(f"   ✅ Generated synthetic dataset with normal/anomalous patterns")
        print(f"   ✅ Extracted meaningful features from images")
        print(f"   ✅ Trained Isolation Forest anomaly detector")
        print(f"   ✅ Evaluated model performance on test data") 
        print(f"   ✅ Demonstrated real-time anomaly detection")
        
        print(f"\n🔧 Model Performance:")
        print(f"   • Uses computer vision feature extraction")
        print(f"   • Isolation Forest for anomaly detection")
        print(f"   • Can identify irregular patterns in images")
        print(f"   • Saved model ready for deployment")
    else:
        print("❌ Pipeline failed. Check error messages above.")