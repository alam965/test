"""
Monopoly Money CNN Classifier

This module contains a CNN model specifically designed to classify different 
denominations of Monopoly money bills.

Monopoly money typically comes in these denominations:
- $1 (White/Light)
- $5 (Pink/Red)  
- $10 (Yellow)
- $20 (Green)
- $50 (Blue)
- $100 (Orange/Red)
- $500 (Gold/Yellow)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MonopolyMoneyClassifier(nn.Module):
    def __init__(self, num_classes=7):
        """
        Initialize the Monopoly Money Classifier CNN
        
        Args:
            num_classes (int): Number of monopoly money denominations to classify
                              Default is 7 for ($1, $5, $10, $20, $50, $100, $500)
        """
        super(MonopolyMoneyClassifier, self).__init__()
        
        # First convolutional block - detect basic features like edges and colors
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(0.25)
        
        # Second convolutional block - detect more complex patterns
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(0.25)
        
        # Third convolutional block - detect denomination-specific features
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(128)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(0.25)
        
        # Adaptive pooling to handle different input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Fully connected layers for final classification
        self.fc1 = nn.Linear(128 * 4 * 4, 512)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.dropout4 = nn.Dropout(0.5)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dropout5 = nn.Dropout(0.3)
        
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # First conv block
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Second conv block
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Third conv block
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Adaptive pooling and flatten
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout4(x)
        
        x = F.relu(self.bn_fc2(self.fc2(x)))
        x = self.dropout5(x)
        
        x = self.fc3(x)
        
        return x

    def get_class_names(self):
        """Return the class names for monopoly money denominations"""
        return ['$1', '$5', '$10', '$20', '$50', '$100', '$500']
