import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from typing import Tuple, List
# import albumentations as A
# from albumentations.pytorch import ToTensorV2

class MRIPreprocessor:
    """Class for preprocessing MRI images"""
    
    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size
        self.train_transforms = self._get_train_transforms()
        self.val_transforms = self._get_val_transforms()
        
    def _get_train_transforms(self):
        """Data augmentation transforms for training"""
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.target_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])
    
    def _get_val_transforms(self):
        """Transforms for validation/testing"""
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])
    
    def normalize_mri(self, image: np.ndarray) -> np.ndarray:
        """Normalize MRI image intensity values"""
        # Convert to float if needed
        if image.dtype != np.float32:
            image = image.astype(np.float32)
            
        # Z-score normalization
        mean = np.mean(image)
        std = np.std(image)
        
        if std > 0:
            image = (image - mean) / std
            
        # Clip extreme values
        image = np.clip(image, -3, 3)
        
        return image
    
    def skull_stripping(self, image: np.ndarray) -> np.ndarray:
        """Simple skull stripping using thresholding and morphological operations"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
        # Thresholding
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological operations
        kernel = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find largest contour (brain)
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Create mask
            mask = np.zeros_like(image)
            cv2.fillPoly(mask, [largest_contour], 255)
            
            # Apply mask
            result = cv2.bitwise_and(image, image, mask=mask)
            
            return result
        
        return image
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)"""
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge channels and convert back
            lab = cv2.merge([l, a, b])
            image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # Apply CLAHE to grayscale image
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            image = clahe.apply(image)
            
        return image
    
    def remove_noise(self, image: np.ndarray) -> np.ndarray:
        """Remove noise using non-local means denoising"""
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        else:
            return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
    
    def crop_brain_region(self, image: np.ndarray) -> np.ndarray:
        """Crop to brain region"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # Find bounding box of brain tissue
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Add padding
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(image.shape[1] - x, w + 2 * padding)
            h = min(image.shape[0] - y, h + 2 * padding)
            
            return image[y:y+h, x:x+w]
        
        return image
    
    def preprocess_image(self, image: np.ndarray, is_training: bool = True) -> torch.Tensor:
        """Complete preprocessing pipeline"""
        # Step 1: Noise reduction
        image = self.remove_noise(image)
        
        # Step 2: Contrast enhancement
        image = self.enhance_contrast(image)
        
        # Step 3: Skull stripping (if applicable)
        image = self.skull_stripping(image)
        
        # Step 4: Crop to brain region
        image = self.crop_brain_region(image)
        
        # Step 5: Normalization
        image = self.normalize_mri(image)
        
        # Step 6: Apply transforms
        if is_training:
            processed = self.train_transforms(image)
        else:
            processed = self.val_transforms(image)
            
        return processed
    
    def preprocess_batch(self, images: List[np.ndarray], is_training: bool = True) -> torch.Tensor:
        """Preprocess a batch of images"""
        processed_images = []
        
        for image in images:
            processed_image = self.preprocess_image(image, is_training)
            processed_images.append(processed_image)
            
        return torch.stack(processed_images)

class SegmentationPreprocessor:
    """Preprocessor specifically for segmentation tasks"""
    
    def __init__(self, target_size: Tuple[int, int] = (256, 256)):
        self.target_size = target_size
        
    def preprocess_segmentation_pair(self, image: np.ndarray, mask: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """Preprocess image-mask pair for segmentation"""
        # Resize both image and mask
        image = cv2.resize(image, self.target_size)
        mask = cv2.resize(mask, self.target_size)
        
        # Normalize image
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensors
        image_tensor = torch.from_numpy(image).unsqueeze(0)  # Add channel dimension
        mask_tensor = torch.from_numpy(mask).long()  # For segmentation
        
        return image_tensor, mask_tensor
    
    def create_segmentation_masks(self, tumor_coordinates: List[Tuple[int, int, int]], 
                                 image_shape: Tuple[int, int]) -> np.ndarray:
        """Create segmentation masks from tumor coordinates"""
        mask = np.zeros(image_shape, dtype=np.uint8)
        
        for x, y, radius in tumor_coordinates:
            cv2.circle(mask, (x, y), radius, 1, -1)  # Fill circle with value 1
            
        return mask

if __name__ == "__main__":
    # Example usage
    preprocessor = MRIPreprocessor()
    
    # Create a sample image
    sample_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    # Preprocess
    processed = preprocessor.preprocess_image(sample_image, is_training=True)
    
    print(f"Original shape: {sample_image.shape}")
    print(f"Processed shape: {processed.shape}")
    print("Preprocessing completed!")
