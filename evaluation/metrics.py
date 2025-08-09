"""
Evaluation metrics for GAN models
Includes FID, LPIPS, and other quality metrics
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import lpips
from scipy import linalg
from torchvision.models import inception_v3
import warnings
warnings.filterwarnings('ignore')


class ImageDataset(Dataset):
    """Simple dataset for loading images from directory"""
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform or transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image


class InceptionFeatureExtractor:
    """Extract features using Inception-v3 for FID calculation"""
    
    def __init__(self, device):
        self.device = device
        self.model = inception_v3(pretrained=True, transform_input=False)
        self.model.fc = torch.nn.Identity()  # Remove final classification layer
        self.model.eval()
        self.model.to(device)
        
    def extract_features(self, dataloader):
        """Extract features from images"""
        features = []
        with torch.no_grad():
            for batch in dataloader:
                batch = batch.to(self.device)
                # Resize to inception input size if needed
                if batch.shape[-1] != 299:
                    batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
                feat = self.model(batch)
                features.append(feat.cpu().numpy())
        
        return np.concatenate(features, axis=0)


def calculate_fid(real_features, fake_features):
    """
    Calculate Fréchet Inception Distance (FID)
    
    Args:
        real_features: Features from real images
        fake_features: Features from generated images
    
    Returns:
        FID score (lower is better)
    """
    # Calculate mean and covariance
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    
    # Calculate FID
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid


def calculate_lpips(real_images, fake_images, device, net='alex'):
    """
    Calculate LPIPS (Learned Perceptual Image Patch Similarity)
    
    Args:
        real_images: Tensor of real images
        fake_images: Tensor of fake images
        device: Computing device
        net: Network to use ('alex', 'vgg', 'squeeze')
    
    Returns:
        Average LPIPS score (lower is better)
    """
    lpips_model = lpips.LPIPS(net=net).to(device)
    
    total_distance = 0.0
    count = 0
    
    with torch.no_grad():
        for real_batch, fake_batch in zip(real_images, fake_images):
            # Normalize to [-1, 1] if not already
            if real_batch.max() > 1.0:
                real_batch = (real_batch / 255.0) * 2.0 - 1.0
            if fake_batch.max() > 1.0:
                fake_batch = (fake_batch / 255.0) * 2.0 - 1.0
                
            distance = lpips_model(real_batch.to(device), fake_batch.to(device))
            total_distance += distance.mean().item()
            count += 1
    
    return total_distance / count if count > 0 else 0.0


def calculate_inception_score(images, device, batch_size=32, splits=10):
    """
    Calculate Inception Score (IS)
    
    Args:
        images: Generated images
        device: Computing device
        batch_size: Batch size for processing
        splits: Number of splits for calculating IS
    
    Returns:
        IS mean and standard deviation
    """
    # Load Inception model
    inception_model = inception_v3(pretrained=True, transform_input=False)
    inception_model.eval()
    inception_model.to(device)
    
    # Get predictions
    preds = []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size].to(device)
            if batch.shape[-1] != 299:
                batch = F.interpolate(batch, size=(299, 299), mode='bilinear', align_corners=False)
            pred = F.softmax(inception_model(batch), dim=1)
            preds.append(pred.cpu().numpy())
    
    preds = np.concatenate(preds, axis=0)
    
    # Calculate IS
    scores = []
    for i in range(splits):
        part = preds[i * (len(preds) // splits): (i + 1) * (len(preds) // splits)]
        kl_div = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, axis=0), 0)))
        kl_div = np.mean(np.sum(kl_div, axis=1))
        scores.append(np.exp(kl_div))
    
    return np.mean(scores), np.std(scores)


class GANEvaluator:
    """Main class for evaluating GAN models"""
    
    def __init__(self, device):
        self.device = device
        self.feature_extractor = InceptionFeatureExtractor(device)
        
    def evaluate_fid(self, real_image_paths, fake_image_paths, batch_size=32):
        """
        Evaluate FID between real and fake images
        
        Args:
            real_image_paths: List of paths to real images
            fake_image_paths: List of paths to fake images
            batch_size: Batch size for processing
        
        Returns:
            FID score
        """
        print(f"Calculating FID for {len(real_image_paths)} real and {len(fake_image_paths)} fake images...")
        
        # Create datasets and dataloaders
        real_dataset = ImageDataset(real_image_paths)
        fake_dataset = ImageDataset(fake_image_paths)
        
        real_loader = DataLoader(real_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        fake_loader = DataLoader(fake_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Extract features
        real_features = self.feature_extractor.extract_features(real_loader)
        fake_features = self.feature_extractor.extract_features(fake_loader)
        
        # Calculate FID
        fid_score = calculate_fid(real_features, fake_features)
        
        print(f"FID Score: {fid_score:.4f}")
        return fid_score
    
    def evaluate_lpips(self, real_image_paths, fake_image_paths, batch_size=16, net='alex'):
        """
        Evaluate LPIPS between real and fake images
        
        Args:
            real_image_paths: List of paths to real images
            fake_image_paths: List of paths to fake images
            batch_size: Batch size for processing
            net: Network to use for LPIPS
        
        Returns:
            LPIPS score
        """
        print(f"Calculating LPIPS for {len(real_image_paths)} real and {len(fake_image_paths)} fake images...")
        
        # Create datasets
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        
        real_dataset = ImageDataset(real_image_paths, transform=transform)
        fake_dataset = ImageDataset(fake_image_paths, transform=transform)
        
        real_loader = DataLoader(real_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        fake_loader = DataLoader(fake_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Calculate LPIPS
        lpips_score = calculate_lpips(real_loader, fake_loader, self.device, net)
        
        print(f"LPIPS Score: {lpips_score:.4f}")
        return lpips_score
    
    def evaluate_inception_score(self, fake_image_paths, batch_size=32):
        """
        Evaluate Inception Score for generated images
        
        Args:
            fake_image_paths: List of paths to fake images
            batch_size: Batch size for processing
        
        Returns:
            IS mean and std
        """
        print(f"Calculating Inception Score for {len(fake_image_paths)} fake images...")
        
        # Load images
        transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        fake_dataset = ImageDataset(fake_image_paths, transform=transform)
        fake_loader = DataLoader(fake_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        
        # Collect all images
        all_images = []
        for batch in fake_loader:
            all_images.append(batch)
        all_images = torch.cat(all_images, dim=0)
        
        # Calculate IS
        is_mean, is_std = calculate_inception_score(all_images, self.device, batch_size)
        
        print(f"Inception Score: {is_mean:.4f} ± {is_std:.4f}")
        return is_mean, is_std
    
    def full_evaluation(self, real_image_paths, fake_image_paths, batch_size=32):
        """
        Run complete evaluation with all metrics
        
        Args:
            real_image_paths: List of paths to real images
            fake_image_paths: List of paths to fake images
            batch_size: Batch size for processing
        
        Returns:
            Dictionary with all metrics
        """
        results = {}
        
        print("="*50)
        print("Starting Full GAN Evaluation")
        print("="*50)
        
        # FID
        try:
            results['fid'] = self.evaluate_fid(real_image_paths, fake_image_paths, batch_size)
        except Exception as e:
            print(f"Error calculating FID: {e}")
            results['fid'] = None
        
        # LPIPS
        try:
            results['lpips'] = self.evaluate_lpips(real_image_paths, fake_image_paths, batch_size//2)
        except Exception as e:
            print(f"Error calculating LPIPS: {e}")
            results['lpips'] = None
        
        # Inception Score
        try:
            is_mean, is_std = self.evaluate_inception_score(fake_image_paths, batch_size)
            results['inception_score_mean'] = is_mean
            results['inception_score_std'] = is_std
        except Exception as e:
            print(f"Error calculating Inception Score: {e}")
            results['inception_score_mean'] = None
            results['inception_score_std'] = None
        
        print("="*50)
        print("Evaluation Results:")
        for metric, value in results.items():
            if value is not None:
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: Failed to calculate")
        print("="*50)
        
        return results