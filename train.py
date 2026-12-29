#!/usr/bin/env python3
"""
Main training script for MRI Cancer Detection System
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path

# Add src directory to path
sys.path.append('src')

from data_loader import DatasetDownloader, get_data_loaders
from preprocessing import MRIPreprocessor, SegmentationPreprocessor
from models import get_model
from training import Trainer, SegmentationTrainer, MultiTaskTrainer
from training import plot_training_history

def setup_directories():
    """Create necessary directories"""
    directories = ['data', 'models', 'logs', 'results']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("Directories created")

def prepare_dataset(data_dir: str = "data", create_sample: bool = True):
    """Prepare dataset for training"""
    print("Preparing dataset...")
    
    # Check for real datasets first
    real_datasets = [
        os.path.join(data_dir, 'final_dataset'),
        os.path.join(data_dir, 'medical_dataset_2'),
        os.path.join(data_dir, 'balanced_real_dataset')
    ]
    
    for dataset_path in real_datasets:
        if os.path.exists(dataset_path):
            print(f"Using real dataset: {dataset_path}")
            return dataset_path
    
    # Fallback to sample dataset
    downloader = DatasetDownloader(data_dir)
    
    if create_sample:
        print("Creating sample dataset...")
        downloader.prepare_sample_dataset()
        print("Sample dataset created")
    else:
        print("To use real datasets, please download from:")
        print("- BraTS: https://www.med.upenn.edu/sbia/brats2020.html")
        print("- TCIA: https://www.cancerimagingarchive.net/")
        print("- Medical Segmentation Decathlon: https://decathlon-10.grand-challenge.org/")
    
    return os.path.join(data_dir, 'sample')

def train_classification_model(data_dir: str, num_epochs: int = 20, batch_size: int = 16):
    """Train classification model"""
    print("Training Classification Model")
    print("=" * 50)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Get data loaders
    print("Loading data...")
    train_loader, test_loader = get_data_loaders(data_dir, batch_size=batch_size)
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("Creating model...")
    model = get_model('resnet_classifier', num_classes=2)
    model.to(device)
    
    # Create trainer
    trainer = Trainer(model, device)
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=num_epochs,
        learning_rate=0.001,
        save_path="models/best_model.pth"
    )
    
    # Plot training history
    plot_training_history(history, "logs/classification_training.png")
    
    print(f"Classification training completed!")
    print(f"Best validation accuracy: {history['best_val_acc']:.2f}%")
    
    return model, history

def train_segmentation_model(data_dir: str, num_epochs: int = 25, batch_size: int = 8):
    """Train segmentation model"""
    print("Training Segmentation Model")
    print("=" * 50)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # For segmentation, we need to create segmentation data loaders
    # This is a simplified version - in practice, you'd need proper segmentation masks
    print("Creating segmentation data loaders...")
    
    # Create dummy segmentation data (in practice, use real masks)
    # This is just for demonstration
    train_loader = create_dummy_segmentation_loader(data_dir, batch_size=batch_size, train=True)
    test_loader = create_dummy_segmentation_loader(data_dir, batch_size=batch_size, train=False)
    
    # Create model
    print("Creating U-Net model...")
    model = get_model('unet', in_channels=1, num_classes=1)
    model.to(device)
    
    # Create trainer
    trainer = SegmentationTrainer(model, device)
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=num_epochs,
        learning_rate=0.001,
        save_path="models/best_segmentation_model.pth"
    )
    
    print(f"Segmentation training completed!")
    print(f"Best validation Dice score: {history['best_val_dice']:.4f}")
    
    return model, history

def train_multitask_model(data_dir: str, num_epochs: int = 30, batch_size: int = 8):
    """Train multi-task model (classification + segmentation)"""
    print("Training Multi-Task Model")
    print("=" * 50)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create multi-task data loaders
    print("Creating multi-task data loaders...")
    train_loader = create_dummy_multitask_loader(data_dir, batch_size=batch_size, train=True)
    test_loader = create_dummy_multitask_loader(data_dir, batch_size=batch_size, train=False)
    
    # Create model
    print("Creating multi-task model...")
    model = get_model('multitask', num_classes=2)
    model.to(device)
    
    # Create trainer
    trainer = MultiTaskTrainer(model, device)
    
    # Train model
    print("Starting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=num_epochs,
        learning_rate=0.001,
        class_weight=1.0,
        seg_weight=1.0,
        save_path="models/best_multitask_model.pth"
    )
    
    print(f"Multi-task training completed!")
    print(f"Best validation accuracy: {history['best_val_acc']:.2f}%")
    
    return model, history

def create_dummy_segmentation_loader(data_dir: str, batch_size: int, train: bool = True):
    """Create dummy segmentation data loader for demonstration"""
    # In practice, this would load real segmentation masks
    # For now, we'll create dummy data
    
    from torch.utils.data import TensorDataset
    
    # Create dummy data
    num_samples = 100 if train else 20
    images = torch.randn(num_samples, 1, 256, 256)
    masks = torch.randint(0, 2, (num_samples, 256, 256)).float()
    
    dataset = TensorDataset(images, masks)
    
    shuffle = train
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return loader

def create_dummy_multitask_loader(data_dir: str, batch_size: int, train: bool = True):
    """Create dummy multi-task data loader for demonstration"""
    from torch.utils.data import TensorDataset
    
    # Create dummy data
    num_samples = 100 if train else 20
    images = torch.randn(num_samples, 1, 224, 224)
    labels = torch.randint(0, 2, (num_samples,))
    masks = torch.randint(0, 2, (num_samples, 224, 224)).float()
    
    dataset = TensorDataset(images, (labels, masks))
    
    shuffle = train
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    return loader

def evaluate_models():
    """Evaluate trained models"""
    print("Evaluating Models")
    print("=" * 50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Evaluate classification model
    if os.path.exists("models/best_model.pth"):
        print("Evaluating classification model...")
        try:
            model = get_model('resnet_classifier', num_classes=2)
            checkpoint = torch.load("models/best_model.pth", map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            
            print(f"Classification model loaded")
            print(f"  - Best validation accuracy: {checkpoint['val_acc']:.2f}%")
            print(f"  - Best validation loss: {checkpoint['val_loss']:.4f}")
        except Exception as e:
            print(f"✗ Error loading classification model: {e}")
    
    # Evaluate segmentation model
    if os.path.exists("models/best_segmentation_model.pth"):
        print("Evaluating segmentation model...")
        try:
            model = get_model('unet', in_channels=1, num_classes=1)
            checkpoint = torch.load("models/best_segmentation_model.pth", map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            
            print(f"Segmentation model loaded")
            print(f"  - Best validation Dice: {checkpoint['val_dice']:.4f}")
            print(f"  - Best validation loss: {checkpoint['val_loss']:.4f}")
        except Exception as e:
            print(f"✗ Error loading segmentation model: {e}")
    
    # Evaluate multi-task model
    if os.path.exists("models/best_multitask_model.pth"):
        print("Evaluating multi-task model...")
        try:
            model = get_model('multitask', num_classes=2)
            checkpoint = torch.load("models/best_multitask_model.pth", map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            
            print(f"Multi-task model loaded")
            print(f"  - Best validation accuracy: {checkpoint['val_acc']:.2f}%")
            print(f"  - Best validation Dice: {checkpoint['val_dice']:.4f}")
        except Exception as e:
            print(f"✗ Error loading multi-task model: {e}")

def main():
    """Main training pipeline"""
    parser = argparse.ArgumentParser(description="Train MRI Cancer Detection Models")
    parser.add_argument("--model", type=str, choices=['classification', 'segmentation', 'multitask', 'all'], 
                       default='all', help="Model type to train")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--no-sample", action='store_true', help="Don't create sample dataset")
    parser.add_argument("--eval-only", action='store_true', help="Only evaluate existing models")
    
    args = parser.parse_args()
    
    print("MRI Cancer Detection System - Training Pipeline")
    print("=" * 60)
    
    # Setup
    setup_directories()
    
    if args.eval_only:
        evaluate_models()
        return
    
    # Prepare dataset
    data_path = prepare_dataset(args.data_dir, create_sample=not args.no_sample)
    
    # Train models based on selection
    if args.model == 'all':
        print("Training all models...")
        train_classification_model(data_path, args.epochs, args.batch_size)
        train_segmentation_model(data_path, args.epochs, args.batch_size)
        train_multitask_model(data_path, args.epochs, args.batch_size)
        
    elif args.model == 'classification':
        train_classification_model(data_path, args.epochs, args.batch_size)
        
    elif args.model == 'segmentation':
        train_segmentation_model(data_path, args.epochs, args.batch_size)
        
    elif args.model == 'multitask':
        train_multitask_model(data_path, args.epochs, args.batch_size)
    
    # Evaluate models
    evaluate_models()
    
    print("Training pipeline completed!")
    print("\nNext steps:")
    print("1. Run the web app: streamlit run src/app.py")
    print("2. Or use inference: python inference_demo.py")
    print("3. Check models/ directory for trained models")
    print("4. Check logs/ directory for training plots")

if __name__ == "__main__":
    main()
