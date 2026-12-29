import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class MRIDataset(Dataset):
    """Custom dataset for loading MRI images"""
    
    def __init__(self, data_dir: str, transform=None, mode='train'):
        self.data_dir = data_dir
        self.transform = transform
        self.mode = mode
        self.image_paths = []
        self.labels = []
        
        # Load dataset paths and labels
        self._load_dataset()
        
    def _load_dataset(self):
        """Load image paths and corresponding labels"""
        # Look for normal and tumor folders
        normal_dir = os.path.join(self.data_dir, 'normal')
        tumor_dir = os.path.join(self.data_dir, 'tumor')
        
        # Load normal images
        if os.path.exists(normal_dir):
            for img_file in os.listdir(normal_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(normal_dir, img_file))
                    self.labels.append(0)  # Normal label
        
        # Load tumor images
        if os.path.exists(tumor_dir):
            for img_file in os.listdir(tumor_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(tumor_dir, img_file))
                    self.labels.append(1)  # Tumor label
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load MRI image
        image = self._load_mri_image(image_path)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label
    
    def _load_mri_image(self, image_path: str) -> np.ndarray:
        """Load MRI image from standard formats"""
        try:
            # Make PIL more forgiving with truncated images
            from PIL import ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            
            # Load standard image formats with error handling
            img = Image.open(image_path).convert('L')  # Convert to grayscale
            return np.array(img)
        except Exception as e:
            # Try alternative loading method
            try:
                import cv2
                img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    return img
            except:
                pass
            
            # If all methods fail, check file size and create placeholder
            file_size = os.path.getsize(image_path)
            if file_size < 1000:  # Very small file, likely corrupted
                # Create a placeholder image
                placeholder = np.random.randint(50, 200, (256, 256), dtype=np.uint8)
                logger.warning(f"Created placeholder for corrupted image: {image_path}")
                return placeholder
            
            raise ValueError(f"Could not load image {image_path}: {str(e)}")
    
    def _generate_sample_mri(self, is_tumor: bool = False) -> np.ndarray:
        """Generate a sample MRI-like image for demonstration"""
        # Create a 256x256 grayscale image
        img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
        
        # Add brain-like structure
        center_x, center_y = 128, 128
        y, x = np.ogrid[:256, :256]
        mask = (x - center_x)**2 + (y - center_y)**2 <= 80**2
        img[mask] = np.random.randint(180, 220, (mask.sum(),), dtype=np.uint8)
        
        if is_tumor:
            # Add tumor-like region
            tumor_x, tumor_y = 140, 120
            tumor_mask = (x - tumor_x)**2 + (y - tumor_y)**2 <= 15**2
            img[tumor_mask] = np.random.randint(240, 255, (tumor_mask.sum(),), dtype=np.uint8)
            
        return img

class DatasetDownloader:
    """Class to download and prepare MRI datasets"""
    
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def prepare_sample_dataset(self):
        """Create a small sample dataset for demonstration"""
        print("Creating sample dataset for demonstration...")
        
        # Create directories
        sample_dir = os.path.join(self.data_dir, 'sample')
        normal_dir = os.path.join(sample_dir, 'normal')
        tumor_dir = os.path.join(sample_dir, 'tumor')
        
        os.makedirs(normal_dir, exist_ok=True)
        os.makedirs(tumor_dir, exist_ok=True)
        
        # Generate sample MRI-like images
        for i in range(10):
            # Normal brain MRI simulation
            normal_img = self._generate_sample_mri(is_tumor=False)
            Image.fromarray(normal_img).save(os.path.join(normal_dir, f'normal_{i:03d}.png'))
            
            # Tumor brain MRI simulation
            tumor_img = self._generate_sample_mri(is_tumor=True)
            Image.fromarray(tumor_img).save(os.path.join(tumor_dir, f'tumor_{i:03d}.png'))
            
        print(f"Sample dataset created in {sample_dir}")
        
    def _generate_sample_mri(self, is_tumor: bool = False) -> np.ndarray:
        """Generate a sample MRI-like image for demonstration"""
        # Create a 256x256 grayscale image
        img = np.random.randint(50, 150, (256, 256), dtype=np.uint8)
        
        # Add brain-like structure
        center_x, center_y = 128, 128
        y, x = np.ogrid[:256, :256]
        mask = (x - center_x)**2 + (y - center_y)**2 <= 80**2
        img[mask] = np.random.randint(180, 220, (mask.sum(),), dtype=np.uint8)
        
        if is_tumor:
            # Add tumor-like region
            tumor_x, tumor_y = 140, 120
            tumor_mask = (x - tumor_x)**2 + (y - tumor_y)**2 <= 15**2
            img[tumor_mask] = np.random.randint(240, 255, (tumor_mask.sum(),), dtype=np.uint8)
            
        return img

def get_data_loaders(data_dir: str, batch_size: int = 32, train_split: float = 0.8) -> Tuple[DataLoader, DataLoader]:
    """Create train and test data loaders"""
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])
    
    # Create dataset
    full_dataset = MRIDataset(data_dir, transform=transform)
    
    if len(full_dataset) == 0:
        raise ValueError(f"No images found in {data_dir}. Please prepare dataset first.")
    
    # Split dataset
    train_size = int(train_split * len(full_dataset))
    test_size = len(full_dataset) - train_size
    
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

if __name__ == "__main__":
    # Example usage
    data_dir = "data"
    
    # Initialize downloader
    downloader = DatasetDownloader(data_dir)
    
    # Create sample dataset
    downloader.prepare_sample_dataset()
    
    print("Dataset preparation completed!")
