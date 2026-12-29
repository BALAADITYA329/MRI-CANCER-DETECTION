#!/usr/bin/env python3
"""
Demo script for MRI Cancer Detection System
"""

import os
import sys
import torch
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

# Add src directory to path
sys.path.append('src')

from data_loader import DatasetDownloader
from preprocessing import MRIPreprocessor
from models import get_model
from training import Trainer
from inference import MRIInference, BatchInference

def create_sample_mri_images():
    """Create sample MRI images for demonstration"""
    print("🔄 Creating sample MRI images...")
    
    # Create demo directory
    demo_dir = "demo_images"
    os.makedirs(demo_dir, exist_ok=True)
    
    # Generate sample images
    for i in range(5):
        # Normal brain MRI
        normal_img = generate_brain_mri(is_tumor=False)
        cv2.imwrite(os.path.join(demo_dir, f"normal_{i+1}.png"), normal_img)
        
        # Tumor brain MRI
        tumor_img = generate_brain_mri(is_tumor=True)
        cv2.imwrite(os.path.join(demo_dir, f"tumor_{i+1}.png"), tumor_img)
    
    print(f"✓ Created 10 sample MRI images in {demo_dir}/")
    return demo_dir

def generate_brain_mri(is_tumor=False, size=(256, 256)):
    """Generate a realistic-looking brain MRI simulation"""
    img = np.zeros(size, dtype=np.uint8)
    
    # Brain structure (elliptical shape)
    center_x, center_y = size[1] // 2, size[0] // 2
    
    # Create brain outline
    for i in range(size[0]):
        for j in range(size[1]):
            # Elliptical brain shape
            dist = ((j - center_x) / 100) ** 2 + ((i - center_y) / 120) ** 2
            if dist <= 1:
                # Brain tissue with varying intensity
                base_intensity = 80 + np.random.randint(-20, 20)
                
                # Add some structure
                if dist < 0.3:  # Inner brain region
                    base_intensity += 40
                
                # Add ventricles (darker regions)
                ventricle_dist = ((j - center_x) / 30) ** 2 + ((i - center_y) / 40) ** 2
                if ventricle_dist < 0.5:
                    base_intensity -= 30
                
                img[i, j] = np.clip(base_intensity, 0, 255)
    
    # Add noise for realism
    noise = np.random.normal(0, 10, size).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add tumor if requested
    if is_tumor:
        # Random tumor location
        tumor_x = center_x + np.random.randint(-60, 60)
        tumor_y = center_y + np.random.randint(-40, 40)
        tumor_radius = np.random.randint(8, 20)
        
        # Create tumor (brighter, irregular shape)
        for i in range(max(0, tumor_y - tumor_radius), min(size[0], tumor_y + tumor_radius)):
            for j in range(max(0, tumor_x - tumor_radius), min(size[1], tumor_x + tumor_radius)):
                dist = np.sqrt((j - tumor_x) ** 2 + (i - tumor_y) ** 2)
                if dist <= tumor_radius:
                    # Irregular tumor boundary
                    if np.random.random() > 0.2:
                        tumor_intensity = 180 + np.random.randint(-20, 30)
                        img[i, j] = min(255, tumor_intensity)
    
    return img

def train_demo_models():
    """Train models on sample data for demonstration"""
    print("\n🧠 Training Demo Models")
    print("=" * 50)
    
    # Create sample dataset
    data_dir = "data"
    downloader = DatasetDownloader(data_dir)
    downloader.prepare_sample_dataset()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Train classification model
    print("\n📊 Training Classification Model...")
    
    # Create simple data loaders
    from torch.utils.data import TensorDataset, DataLoader
    
    # Load sample images
    sample_dir = os.path.join(data_dir, 'sample')
    normal_dir = os.path.join(sample_dir, 'normal')
    tumor_dir = os.path.join(sample_dir, 'tumor')
    
    # Load and preprocess images
    images = []
    labels = []
    
    preprocessor = MRIPreprocessor()
    
    # Load normal images
    for img_file in os.listdir(normal_dir)[:8]:  # Use 8 normal images
        img_path = os.path.join(normal_dir, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            processed = preprocessor.preprocess_image(img, is_training=False)
            images.append(processed)
            labels.append(0)  # Normal label
    
    # Load tumor images
    for img_file in os.listdir(tumor_dir)[:8]:  # Use 8 tumor images
        img_path = os.path.join(tumor_dir, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            processed = preprocessor.preprocess_image(img, is_training=False)
            images.append(processed)
            labels.append(1)  # Tumor label
    
    # Convert to tensors
    images_tensor = torch.stack(images)
    labels_tensor = torch.tensor(labels)
    
    # Create dataset and dataloader
    dataset = TensorDataset(images_tensor, labels_tensor)
    
    # Split into train and test
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    
    # Create and train model
    model = get_model('resnet_classifier', num_classes=2)
    model.to(device)
    
    trainer = Trainer(model, device)
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=5,  # Quick demo training
        learning_rate=0.001,
        save_path="models/best_model.pth"
    )
    
    print(f"✓ Demo classification model trained!")
    print(f"  - Best validation accuracy: {history['best_val_acc']:.2f}%")
    
    return model

def demo_single_image_inference():
    """Demonstrate single image inference"""
    print("\n🔍 Single Image Inference Demo")
    print("=" * 50)
    
    # Create sample images if they don't exist
    demo_dir = create_sample_mri_images()
    
    # Load trained model
    if not os.path.exists("models/best_model.pth"):
        print("No trained model found. Training demo model...")
        train_demo_models()
    
    # Initialize inference
    try:
        inference = MRIInference("models/best_model.pth", "classification")
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Test on sample images
    test_images = [
        os.path.join(demo_dir, "normal_1.png"),
        os.path.join(demo_dir, "tumor_1.png"),
        os.path.join(demo_dir, "normal_2.png"),
        os.path.join(demo_dir, "tumor_2.png")
    ]
    
    print("\n📋 Inference Results:")
    print("-" * 40)
    
    for img_path in test_images:
        if os.path.exists(img_path):
            try:
                result = inference.predict_classification(img_path)
                
                print(f"Image: {os.path.basename(img_path)}")
                print(f"  Prediction: {result['prediction']}")
                print(f"  Confidence: {result['confidence']:.2%}")
                print(f"  Probabilities - Normal: {result['probabilities']['normal']:.2%}, Tumor: {result['probabilities']['tumor']:.2%}")
                
                # Generate visualization
                viz_path = f"demo_results_{os.path.basename(img_path)}"
                inference.visualize_results(img_path, viz_path)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        else:
            print(f"Image not found: {img_path}")
        
        print()

def demo_batch_processing():
    """Demonstrate batch processing"""
    print("\n📁 Batch Processing Demo")
    print("=" * 50)
    
    # Create sample images
    demo_dir = create_sample_mri_images()
    output_dir = "demo_batch_results"
    
    # Load trained model
    if not os.path.exists("models/best_model.pth"):
        print("No trained model found. Training demo model...")
        train_demo_models()
    
    # Initialize batch inference
    try:
        batch_inference = BatchInference("models/best_model.pth", "classification")
        print("✓ Batch inference initialized")
    except Exception as e:
        print(f"Error initializing batch inference: {e}")
        return
    
    # Process batch
    try:
        results = batch_inference.process_directory(demo_dir, output_dir)
        
        print(f"\n✓ Batch processing completed!")
        print(f"  - Processed {len(results)} images")
        
        # Show summary
        tumors_detected = sum(1 for r in results if r['prediction'] == 'Tumor')
        print(f"  - Tumors detected: {tumors_detected}")
        print(f"  - Normal cases: {len(results) - tumors_detected}")
        
        if results:
            avg_confidence = np.mean([r['confidence'] for r in results])
            print(f"  - Average confidence: {avg_confidence:.2%}")
        
    except Exception as e:
        print(f"Error during batch processing: {e}")

def demo_explainable_ai():
    """Demonstrate explainable AI features"""
    print("\n🧠 Explainable AI Demo")
    print("=" * 50)
    
    # Create sample image
    demo_dir = create_sample_mri_images()
    test_image = os.path.join(demo_dir, "tumor_1.png")
    
    # Load trained model
    if not os.path.exists("models/best_model.pth"):
        print("No trained model found. Training demo model...")
        train_demo_models()
    
    # Initialize inference
    try:
        inference = MRIInference("models/best_model.pth", "classification")
        print("✓ Model loaded for explainable AI")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    if not os.path.exists(test_image):
        print(f"Test image not found: {test_image}")
        return
    
    try:
        # Make prediction
        result = inference.predict_classification(test_image)
        print(f"\nPrediction: {result['prediction']} (Confidence: {result['confidence']:.2%})")
        
        # Generate explanations
        print("\n🔍 Generating explanations...")
        
        # Grad-CAM
        try:
            grad_cam = inference.get_grad_cam_explanation(test_image)
            print("✓ Grad-CAM explanation generated")
            
            # Save Grad-CAM visualization
            original = cv2.imread(test_image)
            original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            
            plt.figure(figsize=(12, 4))
            
            plt.subplot(1, 3, 1)
            plt.imshow(original)
            plt.title('Original MRI')
            plt.axis('off')
            
            plt.subplot(1, 3, 2)
            plt.imshow(grad_cam, cmap='jet')
            plt.title('Grad-CAM Heatmap')
            plt.axis('off')
            
            plt.subplot(1, 3, 3)
            plt.imshow(original)
            plt.imshow(grad_cam, cmap='jet', alpha=0.5)
            plt.title('Overlay')
            plt.axis('off')
            
            plt.tight_layout()
            plt.savefig("demo_explainable_ai.png", dpi=150, bbox_inches='tight')
            plt.close()
            
            print("✓ Explainable AI visualization saved as 'demo_explainable_ai.png'")
            
        except Exception as e:
            print(f"Error generating Grad-CAM: {e}")
        
        # Generate detailed report
        report = inference.generate_report(test_image, "demo_report.json")
        print("✓ Detailed report saved as 'demo_report.json'")
        
        # Show key findings
        print("\n📋 Key Findings:")
        for rec in report['recommendations'][:3]:  # Show first 3 recommendations
            print(f"  • {rec}")
        
    except Exception as e:
        print(f"Error during explainable AI demo: {e}")

def main():
    """Main demo function"""
    print("🚀 MRI Cancer Detection System - Demo")
    print("=" * 60)
    
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("demo_images", exist_ok=True)
    os.makedirs("demo_batch_results", exist_ok=True)
    
    print("\nSelect demo to run:")
    print("1. Train demo models")
    print("2. Single image inference")
    print("3. Batch processing")
    print("4. Explainable AI")
    print("5. Run all demos")
    
    try:
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            train_demo_models()
        elif choice == '2':
            demo_single_image_inference()
        elif choice == '3':
            demo_batch_processing()
        elif choice == '4':
            demo_explainable_ai()
        elif choice == '5':
            print("\n🔄 Running all demos...")
            train_demo_models()
            demo_single_image_inference()
            demo_batch_processing()
            demo_explainable_ai()
        else:
            print("Invalid choice. Running single image inference demo...")
            demo_single_image_inference()
    
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError during demo: {e}")
    
    print("\n🎉 Demo completed!")
    print("\nGenerated files:")
    print("  - demo_images/: Sample MRI images")
    print("  - models/: Trained model files")
    print("  - demo_results_*.png: Result visualizations")
    print("  - demo_batch_results/: Batch processing results")
    print("  - demo_explainable_ai.png: Explainable AI visualization")
    print("  - demo_report.json: Detailed analysis report")
    
    print("\nNext steps:")
    print("1. Try the web app: streamlit run src/app.py")
    print("2. Upload your own MRI images for analysis")
    print("3. Explore the source code in src/ directory")

if __name__ == "__main__":
    main()
