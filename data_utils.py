"""
Data preparation utilities for Monopoly Money Classification

This module handles loading, preprocessing, and augmenting monopoly money images
for training the classification model.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List, Optional

class MonopolyMoneyDataset(Dataset):
    def __init__(self, data_dir: str, transform=None, train=True):
        """
        Custom Dataset for Monopoly Money images
        
        Expected directory structure:
        data_dir/
        ├── train/
        │   ├── 1_dollar/
        │   ├── 5_dollar/
        │   ├── 10_dollar/
        │   ├── 20_dollar/
        │   ├── 50_dollar/
        │   ├── 100_dollar/
        │   └── 500_dollar/
        └── test/
            ├── 1_dollar/
            ├── 5_dollar/
            ├── 10_dollar/
            ├── 20_dollar/
            ├── 50_dollar/
            ├── 100_dollar/
            └── 500_dollar/
        
        Args:
            data_dir (str): Root directory containing train/test folders
            transform: PyTorch transforms to apply to images
            train (bool): If True, load training data; if False, load test data
        """
        self.data_dir = data_dir
        self.transform = transform
        self.train = train
        
        # Class names and their corresponding indices
        self.classes = ['1_dollar', '5_dollar', '10_dollar', '20_dollar', 
                       '50_dollar', '100_dollar', '500_dollar']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Build file paths and labels
        self.samples = []
        split_dir = os.path.join(data_dir, 'train' if train else 'test')
        
        for class_name in self.classes:
            class_dir = os.path.join(split_dir, class_name)
            if os.path.exists(class_dir):
                for filename in os.listdir(class_dir):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        filepath = os.path.join(class_dir, filename)
                        self.samples.append((filepath, self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        filepath, label = self.samples[idx]
        image = Image.open(filepath).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data_transforms(input_size: int = 224, augment: bool = True) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for training and validation
    
    Args:
        input_size (int): Target image size (default: 224x224)
        augment (bool): Whether to apply data augmentation for training
    
    Returns:
        Tuple of (train_transform, val_transform)
    """
    
    # Base transforms for all images
    base_transforms = [
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet normalization
    ]
    
    if augment:
        # Training transforms with augmentation
        train_transform = transforms.Compose([
            transforms.Resize((input_size + 32, input_size + 32)),  # Slightly larger for cropping
            transforms.RandomCrop((input_size, input_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose(base_transforms)
    
    # Validation transforms (no augmentation)
    val_transform = transforms.Compose(base_transforms)
    
    return train_transform, val_transform

def create_data_loaders(data_dir: str, batch_size: int = 32, 
                       input_size: int = 224, num_workers: int = 4,
                       augment: bool = True) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders
    
    Args:
        data_dir (str): Root directory containing the dataset
        batch_size (int): Batch size for data loaders
        input_size (int): Input image size
        num_workers (int): Number of worker processes for data loading
        augment (bool): Whether to apply data augmentation
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    
    train_transform, val_transform = get_data_transforms(input_size, augment)
    
    train_dataset = MonopolyMoneyDataset(data_dir, transform=train_transform, train=True)
    val_dataset = MonopolyMoneyDataset(data_dir, transform=val_transform, train=False)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader

def visualize_dataset(data_loader: DataLoader, num_samples: int = 16):
    """
    Visualize samples from the dataset
    
    Args:
        data_loader: DataLoader to sample from
        num_samples: Number of samples to display
    """
    # Get a batch of data
    data_iter = iter(data_loader)
    images, labels = next(data_iter)
    
    # Class names for display
    class_names = ['$1', '$5', '$10', '$20', '$50', '$100', '$500']
    
    # Create subplot grid
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # Denormalize image for display
        img = images[i]
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        img = torch.clamp(img, 0, 1)
        img = img.permute(1, 2, 0)
        
        axes[i].imshow(img)
        axes[i].set_title(f'{class_names[labels[i]]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()

def create_sample_dataset_structure(base_dir: str):
    """
    Create the expected directory structure for the monopoly money dataset
    
    Args:
        base_dir (str): Base directory to create the structure in
    """
    classes = ['1_dollar', '5_dollar', '10_dollar', '20_dollar', 
              '50_dollar', '100_dollar', '500_dollar', 'counterfeit']
    
    for split in ['train', 'test', 'predict']:
        for class_name in classes:
            dir_path = os.path.join(base_dir, split, class_name)
            os.makedirs(dir_path, exist_ok=True)
    
    print(f"Dataset structure created at: {base_dir}")
    print("\nPlace your monopoly money images in the appropriate folders:")
    print("- Train images: 80% of your data")
    print("- Test images: 20% of your data")
    print("\nSupported image formats: .png, .jpg, .jpeg, .bmp, .tiff")
