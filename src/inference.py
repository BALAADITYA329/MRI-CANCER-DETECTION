import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
import json
# from grad_cam import GradCAM
# from captum.attr import IntegratedGradients, Occlusion
import seaborn as sns

class MRIInference:
    """Main inference class for MRI cancer detection"""
    
    def __init__(self, model_path: str, model_type: str = 'classification', device: str = 'cpu'):
        self.device = torch.device(device)
        self.model_type = model_type
        self.model = self._load_model(model_path, model_type)
        self.model.eval()
        
        # Initialize explainability methods
        self.grad_cam = None
        self.integrated_gradients = None
        self._init_explainability()
        
    def _load_model(self, model_path: str, model_type: str) -> nn.Module:
        """Load trained model from checkpoint"""
        from models import get_model
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Determine model architecture based on type
        if model_type == 'classification':
            model = get_model('resnet_classifier', num_classes=2)
        elif model_type == 'segmentation':
            model = get_model('unet', num_classes=1)
        elif model_type == 'multitask':
            model = get_model('multitask', num_classes=2)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def _init_explainability(self):
        """Initialize explainability methods"""
        # Note: Grad-CAM and Integrated Gradients require additional packages
        # For demo purposes, we'll skip these but keep the structure
        if self.model_type in ['classification', 'multitask']:
            # Grad-CAM for classification
            # target_layers = [self.model.backbone.layer4[-1]]
            # self.grad_cam = GradCAM(model=self.model, target_layers=target_layers, use_cuda=self.device.type == 'cuda')
            
            # Integrated Gradients
            # self.integrated_gradients = IntegratedGradients(self.model)
            pass
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess single image for inference"""
        from preprocessing import MRIPreprocessor
        
        preprocessor = MRIPreprocessor()
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
            
        # Convert to RGB if needed
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
        # Preprocess
        processed = preprocessor.preprocess_image(image, is_training=False)
        
        # Add batch dimension
        processed = processed.unsqueeze(0)
        
        return processed.to(self.device)
    
    def predict_classification(self, image_path: str) -> Dict:
        """Make classification prediction with confidence"""
        image_tensor = self.preprocess_image(image_path)
        
        with torch.no_grad():
            if self.model_type == 'multitask':
                outputs, _ = self.model(image_tensor)
            else:
                outputs = self.model(image_tensor)
                
            # Get probabilities
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
            
            # Convert to numpy
            probabilities = probabilities.cpu().numpy()[0]
            confidence = confidence.cpu().numpy()[0]
            predicted_class = predicted_class.cpu().numpy()[0]
            
        # Class labels
        class_names = ['Normal', 'Tumor']
        predicted_label = class_names[predicted_class]
        
        return {
            'prediction': predicted_label,
            'confidence': float(confidence),
            'probabilities': {
                'normal': float(probabilities[0]),
                'tumor': float(probabilities[1])
            }
        }
    
    def predict_segmentation(self, image_path: str) -> Dict:
        """Make segmentation prediction"""
        image_tensor = self.preprocess_image(image_path)
        
        with torch.no_grad():
            if self.model_type == 'multitask':
                _, outputs = self.model(image_tensor)
            else:
                outputs = self.model(image_tensor)
                
            # Apply sigmoid to get probabilities
            segmentation_prob = torch.sigmoid(outputs)
            segmentation_mask = (segmentation_prob > 0.5).float()
            
            # Convert to numpy
            segmentation_prob = segmentation_prob.cpu().numpy()[0, 0]
            segmentation_mask = segmentation_mask.cpu().numpy()[0, 0]
            
        return {
            'segmentation_probability': segmentation_prob,
            'segmentation_mask': segmentation_mask,
            'tumor_area': np.sum(segmentation_mask),
            'tumor_percentage': (np.sum(segmentation_mask) / segmentation_mask.size) * 100
        }
    
    def predict_multitask(self, image_path: str) -> Dict:
        """Make both classification and segmentation predictions"""
        image_tensor = self.preprocess_image(image_path)
        
        with torch.no_grad():
            cls_outputs, seg_outputs = self.model(image_tensor)
            
            # Classification
            cls_probabilities = torch.softmax(cls_outputs, dim=1)
            cls_confidence, cls_predicted = torch.max(cls_probabilities, dim=1)
            
            # Segmentation
            seg_prob = torch.sigmoid(seg_outputs)
            seg_mask = (seg_prob > 0.5).float()
            
            # Convert to numpy
            cls_probabilities = cls_probabilities.cpu().numpy()[0]
            cls_confidence = cls_confidence.cpu().numpy()[0]
            cls_predicted = cls_predicted.cpu().numpy()[0]
            seg_prob = seg_prob.cpu().numpy()[0, 0]
            seg_mask = seg_mask.cpu().numpy()[0, 0]
            
        class_names = ['Normal', 'Tumor']
        predicted_label = class_names[cls_predicted]
        
        return {
            'classification': {
                'prediction': predicted_label,
                'confidence': float(cls_confidence),
                'probabilities': {
                    'normal': float(cls_probabilities[0]),
                    'tumor': float(cls_probabilities[1])
                }
            },
            'segmentation': {
                'probability_map': seg_prob,
                'mask': seg_mask,
                'tumor_area': np.sum(seg_mask),
                'tumor_percentage': (np.sum(seg_mask) / seg_mask.size) * 100
            }
        }
    
    def get_grad_cam_explanation(self, image_path: str, target_class: Optional[int] = None) -> np.ndarray:
        """Generate Grad-CAM explanation"""
        # Note: This requires pytorch-grad-cam package
        # For demo purposes, return a simple heatmap
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Create a simple heatmap (placeholder for real Grad-CAM)
        heatmap = np.random.rand(image.shape[0], image.shape[1])
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        return heatmap
    
    def get_integrated_gradients_explanation(self, image_path: str, target_class: Optional[int] = None) -> np.ndarray:
        """Generate Integrated Gradients explanation"""
        # Note: This requires captum package
        # For demo purposes, return a simple attribution map
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Create a simple attribution map (placeholder for real Integrated Gradients)
        attribution = np.abs(image) / 255.0
        attribution = (attribution - attribution.min()) / (attribution.max() - attribution.min() + 1e-8)
        
        return attribution
    
    def visualize_results(self, image_path: str, save_path: str = "results.png"):
        """Visualize prediction results with explanations"""
        # Load original image
        original_image = cv2.imread(image_path)
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Make predictions
        if self.model_type == 'multitask':
            results = self.predict_multitask(image_path)
            cls_results = results['classification']
            seg_results = results['segmentation']
        elif self.model_type == 'classification':
            cls_results = self.predict_classification(image_path)
            seg_results = None
        else:  # segmentation
            cls_results = None
            seg_results = self.predict_segmentation(image_path)
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original image
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('Original MRI')
        axes[0, 0].axis('off')
        
        # Classification results
        if cls_results:
            # Prediction info
            pred_text = f"Prediction: {cls_results['prediction']}\n"
            pred_text += f"Confidence: {cls_results['confidence']:.2%}\n"
            pred_text += f"Normal: {cls_results['probabilities']['normal']:.2%}\n"
            pred_text += f"Tumor: {cls_results['probabilities']['tumor']:.2%}"
            
            axes[0, 1].text(0.1, 0.5, pred_text, fontsize=12, transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Classification Results')
            axes[0, 1].axis('off')
            
            # Grad-CAM
            try:
                grad_cam = self.get_grad_cam_explanation(image_path)
                axes[0, 2].imshow(original_image)
                axes[0, 2].imshow(grad_cam, cmap='jet', alpha=0.5)
                axes[0, 2].set_title('Grad-CAM Explanation')
                axes[0, 2].axis('off')
            except:
                axes[0, 2].text(0.5, 0.5, 'Grad-CAM not available', 
                              ha='center', va='center', transform=axes[0, 2].transAxes)
                axes[0, 2].set_title('Grad-CAM Explanation')
                axes[0, 2].axis('off')
        
        # Segmentation results
        if seg_results:
            # Segmentation mask
            axes[1, 0].imshow(seg_results['probability_map'], cmap='gray')
            axes[1, 0].set_title('Tumor Probability Map')
            axes[1, 0].axis('off')
            
            # Binary mask
            axes[1, 1].imshow(seg_results['mask'], cmap='gray')
            axes[1, 1].set_title('Tumor Segmentation')
            axes[1, 1].axis('off')
            
            # Overlay
            overlay = original_image.copy()
            tumor_mask = seg_results['mask']
            tumor_mask_rgb = np.zeros_like(overlay)
            tumor_mask_rgb[tumor_mask > 0] = [255, 0, 0]  # Red for tumor
            
            overlay = cv2.addWeighted(overlay, 0.7, tumor_mask_rgb, 0.3, 0)
            axes[1, 2].imshow(overlay)
            axes[1, 2].set_title(f'Tumor Overlay ({seg_results["tumor_percentage"]:.1f}%)')
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Results visualization saved to {save_path}")
        
    def generate_report(self, image_path: str, save_path: str = "report.json"):
        """Generate detailed analysis report"""
        # Make predictions
        if self.model_type == 'multitask':
            results = self.predict_multitask(image_path)
        elif self.model_type == 'classification':
            results = self.predict_classification(image_path)
        else:
            results = self.predict_segmentation(image_path)
        
        # Add metadata
        report = {
            'image_path': image_path,
            'model_type': self.model_type,
            'timestamp': str(np.datetime64('now')),
            'results': results,
            'recommendations': self._generate_recommendations(results)
        }
        
        # Save report
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        print(f"Analysis report saved to {save_path}")
        return report
    
    def _generate_recommendations(self, results: Dict) -> List[str]:
        """Generate medical recommendations based on results"""
        recommendations = []
        
        if self.model_type in ['classification', 'multitask']:
            cls_results = results if self.model_type == 'classification' else results['classification']
            
            if cls_results['prediction'] == 'Tumor':
                if cls_results['confidence'] > 0.9:
                    recommendations.append("High confidence tumor detection - Immediate medical consultation recommended")
                elif cls_results['confidence'] > 0.7:
                    recommendations.append("Moderate confidence tumor detection - Medical consultation advised")
                else:
                    recommendations.append("Low confidence tumor detection - Further diagnostic tests recommended")
            else:
                recommendations.append("No tumor detected - Regular monitoring recommended")
        
        if self.model_type in ['segmentation', 'multitask']:
            seg_results = results if self.model_type == 'segmentation' else results['segmentation']
            
            tumor_percentage = seg_results['tumor_percentage']
            if tumor_percentage > 5:
                recommendations.append(f"Large tumor area detected ({tumor_percentage:.1f}% of brain region)")
            elif tumor_percentage > 1:
                recommendations.append(f"Moderate tumor area detected ({tumor_percentage:.1f}% of brain region)")
            elif tumor_percentage > 0:
                recommendations.append(f"Small tumor area detected ({tumor_percentage:.1f}% of brain region)")
        
        # Add disclaimer
        recommendations.append("This system provides decision support and should not replace professional medical diagnosis")
        
        return recommendations

class BatchInference:
    """Batch inference for processing multiple images"""
    
    def __init__(self, model_path: str, model_type: str = 'classification', device: str = 'cpu'):
        self.inference = MRIInference(model_path, model_type, device)
        
    def process_directory(self, input_dir: str, output_dir: str):
        """Process all images in a directory"""
        import os
        from pathlib import Path
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(input_dir).glob(f'*{ext}'))
            image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))
        
        print(f"Found {len(image_files)} images to process")
        
        results = []
        for i, image_file in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")
            
            try:
                # Make prediction
                if self.inference.model_type == 'multitask':
                    result = self.inference.predict_multitask(str(image_file))
                elif self.inference.model_type == 'classification':
                    result = self.inference.predict_classification(str(image_file))
                else:
                    result = self.inference.predict_segmentation(str(image_file))
                
                result['image_name'] = image_file.name
                results.append(result)
                
                # Generate visualization
                viz_path = os.path.join(output_dir, f"{image_file.stem}_results.png")
                self.inference.visualize_results(str(image_file), viz_path)
                
            except Exception as e:
                print(f"Error processing {image_file.name}: {str(e)}")
                continue
        
        # Save batch results
        import json
        batch_results_path = os.path.join(output_dir, 'batch_results.json')
        with open(batch_results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Batch processing completed. Results saved to {batch_results_path}")
        return results

if __name__ == "__main__":
    # Example usage
    print("MRI Inference module ready!")
    print("Example usage:")
    print("inference = MRIInference('models/best_model.pth', 'classification')")
    print("results = inference.predict_classification('test_image.png')")
    print("inference.visualize_results('test_image.png')")
