"""
Training script for Monopoly Money Classification

This script handles the complete training pipeline including:
- Data loading and preprocessing
- Model training with validation
- Learning rate scheduling
- Model checkpointing
- Performance visualization
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np
import time
import copy
from typing import Dict, List, Tuple
import os

from monopoly_model import MonopolyMoneyClassifier
from data_utils import create_data_loaders, visualize_dataset

class MonopolyMoneyTrainer:
    def __init__(self, data_dir: str, model_save_path: str = 'monopoly_money_model.pth'):
        """
        Initialize the Monopoly Money Trainer
        
        Args:
            data_dir (str): Path to dataset directory
            model_save_path (str): Path to save the trained model
        """
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def prepare_data(self, batch_size: int = 32, input_size: int = 224, 
                    num_workers: int = 4, augment: bool = True):
        """Prepare data loaders"""
        print("Preparing data loaders...")
        self.train_loader, self.val_loader = create_data_loaders(
            self.data_dir, batch_size, input_size, num_workers, augment
        )
        
        print(f"Training samples: {len(self.train_loader.dataset)}")  # type: ignore
        print(f"Validation samples: {len(self.val_loader.dataset)}")  # type: ignore
        
        # Visualize some training samples
        print("Visualizing training samples...")
        visualize_dataset(self.train_loader, num_samples=16)
        
    def initialize_model(self, num_classes: int = 7, pretrained: bool = False):
        """Initialize the model"""
        print("Initializing model...")
        self.model = MonopolyMoneyClassifier(num_classes=num_classes)
        self.model = self.model.to(self.device)
        
        # Print model summary
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    def setup_training(self, learning_rate: float = 0.001, weight_decay: float = 1e-4,
                      scheduler_type: str = 'step'):
        """Setup optimizer, loss function, and scheduler"""
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        if scheduler_type == 'step':
            self.scheduler = StepLR(self.optimizer, step_size=10, gamma=0.5)
        elif scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        else:
            self.scheduler = None
            
        print(f"Optimizer: Adam (lr={learning_rate}, weight_decay={weight_decay})")
        print(f"Scheduler: {scheduler_type}")
        
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            # Print progress
            if batch_idx % 10 == 0:
                print(f'  Batch [{batch_idx}/{len(self.train_loader)}], '
                      f'Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct_predictions / total_samples
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self) -> Tuple[float, float]:
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100 * correct_predictions / total_samples
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs: int = 50, early_stopping_patience: int = 10):
        """Complete training loop"""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Early stopping patience: {early_stopping_patience}")
        
        best_val_acc = 0.0
        best_model_wts = copy.deepcopy(self.model.state_dict())
        epochs_without_improvement = 0
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            print(f'\\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 50)
            
            # Training phase
            train_loss, train_acc = self.train_epoch()
            
            # Validation phase
            val_loss, val_acc = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Record history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Check for best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_wts = copy.deepcopy(self.model.state_dict())
                epochs_without_improvement = 0
                print(f'New best validation accuracy: {best_val_acc:.2f}%')
                
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_wts,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'class_names': self.model.get_class_names()
                }, self.model_save_path)
                
            else:
                epochs_without_improvement += 1
                
            # Early stopping
            if epochs_without_improvement >= early_stopping_patience:
                print(f'\\nEarly stopping after {epoch+1} epochs')
                break
        
        training_time = time.time() - start_time
        print(f'\\nTraining completed in {training_time//60:.0f}m {training_time%60:.0f}s')
        print(f'Best validation accuracy: {best_val_acc:.2f}%')
        
        # Load best model weights
        self.model.load_state_dict(best_model_wts)
        
    def plot_training_history(self):
        """Plot training and validation metrics"""
        epochs = range(1, len(self.train_losses) + 1)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(epochs, self.train_losses, 'bo-', label='Training Loss')
        ax1.plot(epochs, self.val_losses, 'ro-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(epochs, self.train_accuracies, 'bo-', label='Training Accuracy')
        ax2.plot(epochs, self.val_accuracies, 'ro-', label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.show()

def main():
    """Main training function"""
    # Configuration
    DATA_DIR = "monopoly_money_dataset"  # Update this path
    MODEL_SAVE_PATH = "monopoly_money_model.pth"
    
    # Training parameters
    BATCH_SIZE = 32
    INPUT_SIZE = 224
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Check if dataset directory exists
    if not os.path.exists(DATA_DIR):
        print(f"Dataset directory '{DATA_DIR}' not found!")
        print("Please create the dataset structure and add your monopoly money images.")
        from data_utils import create_sample_dataset_structure
        create_sample_dataset_structure(DATA_DIR)
        return
    
    # Initialize trainer
    trainer = MonopolyMoneyTrainer(DATA_DIR, MODEL_SAVE_PATH)
    
    # Prepare data
    trainer.prepare_data(
        batch_size=BATCH_SIZE, 
        input_size=INPUT_SIZE, 
        augment=True
    )
    
    # Initialize model
    trainer.initialize_model(num_classes=7)
    
    # Setup training
    trainer.setup_training(
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        scheduler_type='plateau'
    )
    
    # Train the model
    trainer.train(num_epochs=NUM_EPOCHS, early_stopping_patience=10)
    
    # Plot results
    trainer.plot_training_history()
    
    print(f"\\nModel saved to: {MODEL_SAVE_PATH}")
    print("Training completed successfully!")

if __name__ == "__main__":
    main()
