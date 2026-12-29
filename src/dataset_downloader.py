#!/usr/bin/env python3
"""
Real Medical MRI Dataset Downloader
Downloads datasets from multiple open sources for MRI cancer detection
"""

import os
import sys
import requests
import zipfile
import tarfile
import gdown
import shutil
from pathlib import Path
import pandas as pd
from typing import List, Dict, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MedicalDatasetDownloader:
    """Downloads real medical MRI datasets from various sources"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
        # Dataset configurations
        self.datasets = {
            "brain_tumor_mri": {
                "name": "Brain Tumor MRI Dataset",
                "source": "Kaggle",
                "url": "https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection",
                "type": "classification",
                "size": "~200MB",
                "description": "Brain MRI images for tumor detection"
            },
            "tcia_brain": {
                "name": "TCIA Brain Tumor Dataset",
                "source": "TCIA",
                "url": "https://wiki.cancerimagingarchive.net/display/Public/Brain-Tumor-Progression",
                "type": "classification",
                "size": "~1GB",
                "description": "Real brain tumor cases from TCIA"
            },
            "figshare_brain": {
                "name": "Figshare Brain MRI Dataset",
                "source": "Figshare",
                "url": "https://figshare.com/articles/dataset/brain_tumor_dataset/15124273",
                "type": "classification",
                "size": "~500MB",
                "description": "Brain tumor MRI dataset with annotations"
            },
            "github_medical": {
                "name": "Medical MRI Collection",
                "source": "GitHub",
                "url": "https://github.com/ICBHI/heart-sound-murmur-dataset",
                "type": "reference",
                "size": "~300MB",
                "description": "Medical imaging datasets collection"
            }
        }
    
    def download_kaggle_dataset(self, dataset_name: str) -> bool:
        """Download dataset from Kaggle"""
        try:
            import kaggle
            
            logger.info(f"Downloading {dataset_name} from Kaggle...")
            
            # Create Kaggle API instance
            kaggle_api = kaggle.KaggleApi()
            
            # Dataset info
            dataset_info = self.datasets[dataset_name]
            
            # Extract Kaggle dataset identifier from URL
            if "navoneel/brain-mri-images-for-brain-tumor-detection" in dataset_info["url"]:
                kaggle_dataset = "navoneel/brain-mri-images-for-brain-tumor-detection"
            else:
                logger.error(f"Kaggle dataset not configured for {dataset_name}")
                return False
            
            # Download dataset
            kaggle_api.dataset_download_files(
                kaggle_dataset,
                path=str(self.data_dir / dataset_name),
                unzip=True
            )
            
            logger.info(f"Successfully downloaded {dataset_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading from Kaggle: {str(e)}")
            return False
    
    def download_gdrive_dataset(self, dataset_name: str, file_id: str) -> bool:
        """Download dataset from Google Drive"""
        try:
            logger.info(f"Downloading {dataset_name} from Google Drive...")
            
            # Download file
            url = f"https://drive.google.com/uc?id={file_id}"
            output_path = self.data_dir / f"{dataset_name}.zip"
            
            gdown.download(url, str(output_path), quiet=False)
            
            # Extract dataset
            with zipfile.ZipFile(output_path, 'r') as zip_ref:
                extract_path = self.data_dir / dataset_name
                extract_path.mkdir(exist_ok=True)
                zip_ref.extractall(extract_path)
            
            # Clean up zip file
            output_path.unlink()
            
            logger.info(f"Successfully downloaded and extracted {dataset_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading from Google Drive: {str(e)}")
            return False
    
    def download_figshare_dataset(self, dataset_name: str) -> bool:
        """Download dataset from Figshare"""
        try:
            logger.info(f"Downloading {dataset_name} from Figshare...")
            
            # Figshare API endpoint
            article_id = "15124273"  # Brain tumor dataset
            base_url = "https://api.figshare.com/v2"
            
            # Get article files
            response = requests.get(f"{base_url}/articles/{article_id}/files")
            response.raise_for_status()
            
            files = response.json()
            
            # Download each file
            dataset_path = self.data_dir / dataset_name
            dataset_path.mkdir(exist_ok=True)
            
            for file_info in files:
                download_url = file_info["download_url"]
                file_name = file_info["name"]
                
                logger.info(f"Downloading {file_name}...")
                
                # Download file
                response = requests.get(download_url, stream=True)
                response.raise_for_status()
                
                # Save file
                file_path = dataset_path / file_name
                with open(file_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                # Extract if it's a zip file
                if file_name.endswith('.zip'):
                    with zipfile.ZipFile(file_path, 'r') as zip_ref:
                        zip_ref.extractall(dataset_path)
                    file_path.unlink()
            
            logger.info(f"Successfully downloaded {dataset_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading from Figshare: {str(e)}")
            return False
    
    def download_github_dataset(self, repo_url: str, dataset_name: str) -> bool:
        """Download dataset from GitHub"""
        try:
            logger.info(f"Cloning {dataset_name} from GitHub...")
            
            import subprocess
            
            # Clone repository
            repo_path = self.data_dir / dataset_name
            if repo_path.exists():
                shutil.rmtree(repo_path)
            
            result = subprocess.run(
                ["git", "clone", repo_url, str(repo_path)],
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                logger.info(f"Successfully cloned {dataset_name}")
                return True
            else:
                logger.error(f"Git clone failed: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Error downloading from GitHub: {str(e)}")
            return False
    
    def download_brain_tumor_dataset(self) -> bool:
        """Download brain tumor MRI dataset"""
        logger.info("Downloading Brain Tumor MRI Dataset...")
        
        # Try multiple sources
        sources = [
            {
                "name": "Google Drive - Brain Tumor Dataset",
                "file_id": "1r9_Aq_QhMqTqGm3uT_2aIu1Q4N9YB3JX",
                "method": "gdrive"
            },
            {
                "name": "Alternative Brain MRI Dataset",
                "url": "https://github.com/mrinal054/Brain-Tumor-Detection",
                "method": "github"
            }
        ]
        
        for source in sources:
            logger.info(f"Trying source: {source['name']}")
            
            if source["method"] == "gdrive":
                success = self.download_gdrive_dataset("brain_tumor_mri", source["file_id"])
            elif source["method"] == "github":
                success = self.download_github_dataset(source["url"], "brain_tumor_mri")
            
            if success:
                # Organize the dataset
                self.organize_brain_tumor_dataset()
                return True
        
        logger.error("All sources failed for brain tumor dataset")
        return False
    
    def organize_brain_tumor_dataset(self):
        """Organize brain tumor dataset into proper structure"""
        logger.info("Organizing brain tumor dataset...")
        
        # Create organized directories
        organized_path = self.data_dir / "brain_tumor_organized"
        organized_path.mkdir(exist_ok=True)
        
        normal_path = organized_path / "normal"
        tumor_path = organized_path / "tumor"
        
        normal_path.mkdir(exist_ok=True)
        tumor_path.mkdir(exist_ok=True)
        
        # Look for downloaded dataset and organize
        possible_paths = [
            self.data_dir / "brain_tumor_mri",
            self.data_dir / "Brain-Tumor-Detection",
            self.data_dir / "brain_tumor_dataset"
        ]
        
        for path in possible_paths:
            if path.exists():
                self._organize_from_path(path, normal_path, tumor_path)
                break
    
    def _organize_from_path(self, source_path: Path, normal_path: Path, tumor_path: Path):
        """Organize images from a source path"""
        logger.info(f"Organizing from {source_path}")
        
        # Look for common dataset structures
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        # Recursively find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(source_path.rglob(f"*{ext}"))
            image_files.extend(source_path.rglob(f"*{ext.upper()}"))
        
        logger.info(f"Found {len(image_files)} image files")
        
        # Try to categorize based on folder names
        for img_file in image_files:
            parent_name = img_file.parent.name.lower()
            
            # Check folder names for tumor/normal indicators
            if any(keyword in parent_name for keyword in ['tumor', 'cancer', 'malignant', 'positive']):
                shutil.copy2(img_file, tumor_path / img_file.name)
            elif any(keyword in parent_name for keyword in ['normal', 'healthy', 'benign', 'negative', 'no_tumor']):
                shutil.copy2(img_file, normal_path / img_file.name)
            else:
                # If unclear, put in tumor folder (default)
                shutil.copy2(img_file, tumor_path / img_file.name)
        
        logger.info(f"Organized {len(list(normal_path.glob('*')))} normal images")
        logger.info(f"Organized {len(list(tumor_path.glob('*')))} tumor images")
    
    def download_medical_segmentation_decathlon(self) -> bool:
        """Download Medical Segmentation Decathlon dataset"""
        logger.info("Downloading Medical Segmentation Decathlon...")
        
        try:
            # Download brain tumor task from Decathlon
            url = "https://msd-for-medical-imaging.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
            
            logger.info("Downloading BrainTumour task from MSD...")
            
            # Download the tar file
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            tar_path = self.data_dir / "Task01_BrainTumour.tar"
            with open(tar_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Extract the tar file
            logger.info("Extracting dataset...")
            with tarfile.open(tar_path, 'r') as tar:
                tar.extractall(self.data_dir)
            
            # Clean up
            tar_path.unlink()
            
            logger.info("Medical Segmentation Decathlon downloaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error downloading MSD dataset: {str(e)}")
            return False
    
    def create_sample_from_real_data(self) -> bool:
        """Create a balanced sample from real data"""
        logger.info("Creating balanced sample from real data...")
        
        # Look for real datasets
        real_data_paths = [
            self.data_dir / "brain_tumor_organized",
            self.data_dir / "Task01_BrainTumour",
        ]
        
        sample_path = self.data_dir / "real_sample"
        sample_path.mkdir(exist_ok=True)
        
        normal_sample = sample_path / "normal"
        tumor_sample = sample_path / "tumor"
        
        normal_sample.mkdir(exist_ok=True)
        tumor_sample.mkdir(exist_ok=True)
        
        found_images = False
        
        for data_path in real_data_paths:
            if data_path.exists():
                logger.info(f"Processing {data_path}")
                
                # Find normal and tumor images
                normal_images = list((data_path / "normal").glob("*")) if (data_path / "normal").exists() else []
                tumor_images = list((data_path / "tumor").glob("*")) if (data_path / "tumor").exists() else []
                
                # If structure is different, try to find images
                if not normal_images and not tumor_images:
                    # Look for images in subdirectories
                    all_images = []
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                        all_images.extend(data_path.rglob(f"*{ext}"))
                    
                    # Split evenly (this is a simple approach)
                    mid = len(all_images) // 2
                    normal_images = all_images[:mid]
                    tumor_images = all_images[mid:]
                
                # Copy sample images (limit to 50 each)
                sample_size = min(50, len(normal_images), len(tumor_images))
                
                for i in range(sample_size):
                    if i < len(normal_images):
                        shutil.copy2(normal_images[i], normal_sample / f"normal_{i:03d}.png")
                    if i < len(tumor_images):
                        shutil.copy2(tumor_images[i], tumor_sample / f"tumor_{i:03d}.png")
                
                found_images = True
                break
        
        if found_images:
            normal_count = len(list(normal_sample.glob("*")))
            tumor_count = len(list(tumor_sample.glob("*")))
            
            logger.info(f"Created sample with {normal_count} normal and {tumor_count} tumor images")
            return True
        else:
            logger.warning("No real data found, keeping synthetic dataset")
            return False
    
    def download_all_datasets(self) -> Dict[str, bool]:
        """Download all available datasets"""
        results = {}
        
        logger.info("Starting comprehensive dataset download...")
        
        # Download brain tumor dataset
        results["brain_tumor"] = self.download_brain_tumor_dataset()
        
        # Download Medical Segmentation Decathlon
        results["msd_brain"] = self.download_medical_segmentation_decathlon()
        
        # Create balanced sample
        results["sample_created"] = self.create_sample_from_real_data()
        
        return results
    
    def get_dataset_info(self) -> Dict:
        """Get information about available datasets"""
        info = {
            "data_directory": str(self.data_dir),
            "available_datasets": {},
            "sample_stats": {}
        }
        
        # Check for datasets
        for dataset_name in self.datasets:
            dataset_path = self.data_dir / dataset_name
            if dataset_path.exists():
                info["available_datasets"][dataset_name] = {
                    "path": str(dataset_path),
                    "size": sum(f.stat().st_size for f in dataset_path.rglob('*') if f.is_file()),
                    "file_count": len(list(dataset_path.rglob('*')))
                }
        
        # Check sample dataset
        sample_path = self.data_dir / "real_sample"
        if sample_path.exists():
            normal_count = len(list((sample_path / "normal").glob("*"))) if (sample_path / "normal").exists() else 0
            tumor_count = len(list((sample_path / "tumor").glob("*"))) if (sample_path / "tumor").exists() else 0
            
            info["sample_stats"] = {
                "normal_images": normal_count,
                "tumor_images": tumor_count,
                "total_images": normal_count + tumor_count
            }
        
        return info

def main():
    """Main function to download datasets"""
    downloader = MedicalDatasetDownloader()
    
    print("MRI Cancer Detection - Real Dataset Downloader")
    print("=" * 60)
    
    # Download all datasets
    results = downloader.download_all_datasets()
    
    print("\nDownload Results:")
    print("-" * 30)
    for dataset, success in results.items():
        status = "Success" if success else "Failed"
        print(f"{dataset}: {status}")
    
    # Get dataset info
    info = downloader.get_dataset_info()
    
    print("\nDataset Information:")
    print("-" * 30)
    print(f"Data Directory: {info['data_directory']}")
    
    if info['available_datasets']:
        print("Available Datasets:")
        for name, details in info['available_datasets'].items():
            print(f"  {name}: {details['file_count']} files, {details['size']/1024/1024:.1f}MB")
    
    if info['sample_stats']:
        print("Sample Dataset:")
        stats = info['sample_stats']
        print(f"  Normal: {stats['normal_images']} images")
        print(f"  Tumor: {stats['tumor_images']} images")
        print(f"  Total: {stats['total_images']} images")
    
    print("\nNext steps:")
    print("1. Update train.py to use the new dataset path")
    print("2. Retrain models with real data")
    print("3. Evaluate performance improvements")

if __name__ == "__main__":
    main()
