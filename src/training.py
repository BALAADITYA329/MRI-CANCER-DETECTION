import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Dict, List, Tuple
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

class Trainer:
    """Base trainer class for MRI models"""
    
    def __init__(self, model: nn.Module, device: torch.device, log_dir: str = "logs"):
        self.model = model
        self.device = device
        self.log_dir = log_dir
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def train_epoch(self, train_loader: DataLoader, criterion: nn.Module, 
                   optimizer: optim.Optimizer) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, targets) in enumerate(tqdm(train_loader, desc="Training")):
            data, targets = data.to(self.device), targets.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(data)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
            # Print progress
            if batch_idx % 5 == 0:
                print(f"Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, val_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch_idx, (data, targets) in enumerate(tqdm(val_loader, desc="Validation")):
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                loss = criterion(outputs, targets)
                
                running_loss += loss.item()
                
                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
                
                # Print progress
                if batch_idx % 5 == 0:
                    print(f"Val Batch {batch_idx}/{len(val_loader)}, Loss: {loss.item():.4f}")
                
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int, learning_rate: float = 0.001, 
              save_path: str = "best_model.pth") -> Dict:
        """Main training loop"""
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
        
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            
            # Validation
            val_loss, val_acc = self.validate_epoch(val_loader, criterion)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, save_path)
                print(f"New best model saved with accuracy: {val_acc:.2f}%")
                
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'best_val_acc': best_val_acc
        }

class SegmentationTrainer:
    """Trainer for segmentation models"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_dices = []
        self.val_dices = []
        
    def dice_coefficient(self, predicted: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
        """Calculate Dice coefficient"""
        predicted = torch.sigmoid(predicted)
        predicted = (predicted > 0.5).float()
        
        intersection = (predicted * target).sum()
        union = predicted.sum() + target.sum()
        
        dice = (2. * intersection + smooth) / (union + smooth)
        return dice.item()
    
    def train_epoch(self, train_loader: DataLoader, criterion: nn.Module, 
                   optimizer: optim.Optimizer) -> Tuple[float, float]:
        """Train segmentation model for one epoch"""
        self.model.train()
        running_loss = 0.0
        running_dice = 0.0
        
        for batch_idx, (images, masks) in enumerate(tqdm(train_loader, desc="Training")):
            images, masks = images.to(self.device), masks.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, masks.float())
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            running_dice += self.dice_coefficient(outputs, masks)
            
        epoch_loss = running_loss / len(train_loader)
        epoch_dice = running_dice / len(train_loader)
        
        return epoch_loss, epoch_dice
    
    def validate_epoch(self, val_loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """Validate segmentation model for one epoch"""
        self.model.eval()
        running_loss = 0.0
        running_dice = 0.0
        
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(tqdm(val_loader, desc="Validation")):
                images, masks = images.to(self.device), masks.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, masks.float())
                
                running_loss += loss.item()
                running_dice += self.dice_coefficient(outputs, masks)
                
        epoch_loss = running_loss / len(val_loader)
        epoch_dice = running_dice / len(val_loader)
        
        return epoch_loss, epoch_dice
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int, learning_rate: float = 0.001, 
              save_path: str = "best_segmentation_model.pth") -> Dict:
        """Main training loop for segmentation"""
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
        
        best_val_dice = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Training
            train_loss, train_dice = self.train_epoch(train_loader, criterion, optimizer)
            
            # Validation
            val_loss, val_dice = self.validate_epoch(val_loader, criterion)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_dices.append(train_dice)
            self.val_dices.append(val_dice)
            
            print(f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
            
            # Save best model
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_dice': val_dice,
                    'val_loss': val_loss,
                }, save_path)
                print(f"New best model saved with Dice: {val_dice:.4f}")
                
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_dices': self.train_dices,
            'val_dices': self.val_dices,
            'best_val_dice': best_val_dice
        }

class MultiTaskTrainer:
    """Trainer for multi-task models (classification + segmentation)"""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int, learning_rate: float = 0.001, 
              class_weight: float = 1.0, seg_weight: float = 1.0,
              save_path: str = "best_multitask_model.pth") -> Dict:
        """Main training loop for multi-task learning"""
        
        criterion_cls = nn.CrossEntropyLoss()
        criterion_seg = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-5)
        
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Training
            train_loss, train_acc, train_dice = self._train_epoch(
                train_loader, criterion_cls, criterion_seg, optimizer, 
                class_weight, seg_weight
            )
            
            # Validation
            val_loss, val_acc, val_dice = self._validate_epoch(
                val_loader, criterion_cls, criterion_seg, class_weight, seg_weight
            )
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Train Dice: {train_dice:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val Dice: {val_dice:.4f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_dice': val_dice,
                }, save_path)
                print(f"New best model saved with accuracy: {val_acc:.2f}%")
                
        return {'best_val_acc': best_val_acc}
    
    def _train_epoch(self, train_loader: DataLoader, criterion_cls: nn.Module, 
                    criterion_seg: nn.Module, optimizer: optim.Optimizer,
                    class_weight: float, seg_weight: float) -> Tuple[float, float, float]:
        """Train multi-task model for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        running_dice = 0.0
        
        for batch_idx, (images, (labels, masks)) in enumerate(tqdm(train_loader, desc="Training")):
            images, labels, masks = images.to(self.device), labels.to(self.device), masks.to(self.device)
            
            optimizer.zero_grad()
            cls_outputs, seg_outputs = self.model(images)
            
            cls_loss = criterion_cls(cls_outputs, labels)
            seg_loss = criterion_seg(seg_outputs, masks.float())
            
            total_loss = class_weight * cls_loss + seg_weight * seg_loss
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            
            # Classification accuracy
            _, predicted = torch.max(cls_outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Segmentation Dice
            seg_pred = torch.sigmoid(seg_outputs)
            seg_pred = (seg_pred > 0.5).float()
            intersection = (seg_pred * masks).sum()
            union = seg_pred.sum() + masks.sum()
            dice = (2. * intersection + 1e-6) / (union + 1e-6)
            running_dice += dice.item()
            
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        epoch_dice = running_dice / len(train_loader)
        
        return epoch_loss, epoch_acc, epoch_dice
    
    def _validate_epoch(self, val_loader: DataLoader, criterion_cls: nn.Module,
                       criterion_seg: nn.Module, class_weight: float, seg_weight: float) -> Tuple[float, float, float]:
        """Validate multi-task model for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        running_dice = 0.0
        
        with torch.no_grad():
            for batch_idx, (images, (labels, masks)) in enumerate(tqdm(val_loader, desc="Validation")):
                images, labels, masks = images.to(self.device), labels.to(self.device), masks.to(self.device)
                
                cls_outputs, seg_outputs = self.model(images)
                
                cls_loss = criterion_cls(cls_outputs, labels)
                seg_loss = criterion_seg(seg_outputs, masks.float())
                
                total_loss = class_weight * cls_loss + seg_weight * seg_loss
                running_loss += total_loss.item()
                
                # Classification accuracy
                _, predicted = torch.max(cls_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Segmentation Dice
                seg_pred = torch.sigmoid(seg_outputs)
                seg_pred = (seg_pred > 0.5).float()
                intersection = (seg_pred * masks).sum()
                union = seg_pred.sum() + masks.sum()
                dice = (2. * intersection + 1e-6) / (union + 1e-6)
                running_dice += dice.item()
                
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        epoch_dice = running_dice / len(val_loader)
        
        return epoch_loss, epoch_acc, epoch_dice

def plot_training_history(history: Dict, save_path: str = "training_history.png"):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss plots
    axes[0, 0].plot(history['train_losses'], label='Train Loss')
    axes[0, 0].plot(history['val_losses'], label='Val Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    
    # Accuracy plots
    axes[0, 1].plot(history['train_accuracies'], label='Train Acc')
    axes[0, 1].plot(history['val_accuracies'], label='Val Acc')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    
    # Dice plots (for segmentation)
    if 'train_dices' in history:
        axes[1, 0].plot(history['train_dices'], label='Train Dice')
        axes[1, 0].plot(history['val_dices'], label='Val Dice')
        axes[1, 0].set_title('Training and Validation Dice Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Dice Score')
        axes[1, 0].legend()
    
    # Remove empty subplot
    axes[1, 1].remove()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training history plot saved to {save_path}")

if __name__ == "__main__":
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("Training module ready!")
