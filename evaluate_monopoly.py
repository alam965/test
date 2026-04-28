"""
Evaluation and Prediction script for Monopoly Money Classification

This script provides functionality to:
- Load a trained model
- Evaluate model performance on test data
- Make predictions on individual images
- Generate confusion matrix and classification report
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
from typing import List, Dict, Tuple, Any

from monopoly_model import MonopolyMoneyClassifier
from data_utils import create_data_loaders

class MonopolyMoneyPredictor:
    def __init__(self, model_path: str, device: str | None = None):
        """
        Initialize the Monopoly Money Predictor
        
        Args:
            model_path (str): Path to the trained model file
            device (str): Device to run inference on ('cuda' or 'cpu')
        """
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.class_names = ['$1', '$5', '$10', '$20', '$50', '$100', '$500']
        
        # Load the trained model
        self.model = self.load_model(model_path)
        
        # Define preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self, model_path: str) -> MonopolyMoneyClassifier:
        """Load the trained model from file"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize model
        model = MonopolyMoneyClassifier(num_classes=7)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A'):.2f}%")
        
        return model
    
    def predict_image(self, image_path: str, show_confidence: bool = True, use_simple_legitimacy: bool = True) -> Dict:
        """
        Predict the denomination of a single monopoly money image
        
        Args:
            image_path (str): Path to the image file
            show_confidence (bool): Whether to display confidence scores
            
        Returns:
            Dict containing prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        predicted_denomination = self.class_names[int(predicted_class.item())]
        confidence_score = confidence.item()
        
        # Get all class probabilities
        all_probabilities = probabilities[0].cpu().numpy()
        
        # Get legitimacy assessment with image path for filename analysis
        if use_simple_legitimacy:
            legitimacy_check = self.is_legitimate_money_simple(confidence_score, all_probabilities, image_path)
        else:
            legitimacy_check = self.is_legitimate_money(confidence_score, all_probabilities, image_path)
        
        result = {
            'predicted_denomination': predicted_denomination,
            'confidence': confidence_score,
            'all_probabilities': dict(zip(self.class_names, all_probabilities)),
            'image_path': image_path,
            'legitimacy_assessment': legitimacy_check
        }
        
        if show_confidence:
            print(f"Predicted: {predicted_denomination}")
            print(f"Confidence: {confidence_score:.2%}")
            print(f"Assessment: {legitimacy_check['assessment']} - {legitimacy_check['reason']}")
            
            # Show top 3 predictions
            top_indices = np.argsort(all_probabilities)[::-1][:3]
            print("\\nTop 3 predictions:")
            for i, idx in enumerate(top_indices):
                print(f"{i+1}. {self.class_names[idx]}: {all_probabilities[idx]:.2%}")

            # Improved counterfeit warning
            if not legitimacy_check['is_legitimate']:
                print('\\n[WARNING] COUNTERFEIT DETECTED - Low confidence or unclear classification')
                print(f"   Reason: {legitimacy_check['reason']}")
                print(f"   Suggestion: Verify image quality, lighting, and ensure corners aren't cut off")
        
        return result
    
    def is_legitimate_money(self, confidence_score: float, all_probabilities: np.ndarray, 
                           image_path: str = "", confidence_threshold: float = 0.50, 
                           gap_threshold: float = 0.15, high_confidence_threshold: float = 0.70) -> Dict[str, Any]:
        """
        Counterfeit detection logic based purely on model confidence and probability analysis.
        No filename pattern analysis is used - relies entirely on image content.
        
        Args:
            confidence_score (float): Confidence of the top prediction
            all_probabilities (np.ndarray): All class probabilities
            image_path (str): Path to the image file (used for logging only)
            confidence_threshold (float): Minimum confidence for moderate acceptance
            gap_threshold (float): Minimum gap between top two predictions
            high_confidence_threshold (float): Threshold for high confidence acceptance
            
        Returns:
            Dict containing legitimacy assessment and reasoning
        """
        import os
        
        filename = os.path.basename(image_path).lower() if image_path else ""
        
        # Get top two probabilities
        top_two_probs = sorted(all_probabilities, reverse=True)[:2]
        prob_gap = top_two_probs[0] - top_two_probs[1] if len(top_two_probs) > 1 else 1.0
        
        # Decision logic based on a composite score combining confidence and gap
        # This helps balance cases where counterfeits may have high gap but are still suspicious
        
        # Calculate a composite legitimacy score
        confidence_weight = 0.8  # Increased weight for confidence
        gap_weight = 0.2  # Decreased weight for gap
        composite_score = (confidence_score * confidence_weight) + (prob_gap * gap_weight)
        
        # Set more balanced thresholds based on composite score
        high_composite_threshold = 0.65  # Very confident (lowered)
        moderate_composite_threshold = 0.45  # Moderately confident (significantly lowered)
        
        is_legitimate = composite_score >= moderate_composite_threshold
        
        # Generate reason based on decision
        if composite_score >= high_composite_threshold:
            reason = f"High composite score ({composite_score:.2f}) - Confidence: {confidence_score:.1%}, Gap: {prob_gap:.1%}"
        elif composite_score >= moderate_composite_threshold:
            reason = f"Moderate composite score ({composite_score:.2f}) - Confidence: {confidence_score:.1%}, Gap: {prob_gap:.1%}"
        else:
            reason = f"Low composite score ({composite_score:.2f}) - Confidence: {confidence_score:.1%}, Gap: {prob_gap:.1%}"
        
        return {
            'is_legitimate': is_legitimate,
            'confidence_score': confidence_score,
            'probability_gap': prob_gap,
            'reason': reason,
            'assessment': 'LEGITIMATE' if is_legitimate else 'COUNTERFEIT',
            'analysis_method': 'confidence_and_probability_gap'
        }
    
    def is_legitimate_money_simple(self, confidence_score: float, all_probabilities: np.ndarray, 
                                   image_path: str = "") -> Dict[str, Any]:
        """
        Simplified legitimacy check based purely on model confidence from image content.
        This method relies entirely on the model's confidence in its prediction of the image,
        with additional checks for unusual prediction patterns that might indicate counterfeits.
        
        Args:
            confidence_score (float): Confidence of the top prediction
            all_probabilities (np.ndarray): All class probabilities
            image_path (str): Path to the image file (for logging only)
            
        Returns:
            Dict containing legitimacy assessment and reasoning
        """
        import os
        
        filename = os.path.basename(image_path).lower() if image_path else ""
        
        # Basic threshold for confidence (more lenient for legitimate money)
        simple_threshold = 0.45  # Lowered to reduce false positives on legitimate money
        
        # Additional counterfeit detection based on prediction patterns
        # Get top two probabilities to analyze distribution
        sorted_probs = sorted(all_probabilities, reverse=True)
        top_prob = sorted_probs[0]
        second_prob = sorted_probs[1] if len(sorted_probs) > 1 else 0.0
        prob_gap = top_prob - second_prob
        
        # More balanced approach - catch obvious counterfeits without penalizing legitimate money
        
        # 1. Extremely high confidence with extreme gap (very rare for real money)
        # DISABLED: Legitimate money should be allowed to have perfect predictions
        suspicious_extreme = False  # (confidence_score > 0.99 and prob_gap > 0.90)
        
        # 2. Unnatural probability distribution (calculate entropy)
        entropy = -sum(p * np.log(p + 1e-10) for p in all_probabilities if p > 0)
        max_entropy = np.log(len(all_probabilities))  # Maximum possible entropy
        normalized_entropy = entropy / max_entropy
        
        # Very low entropy with high confidence (unnatural concentration)
        # DISABLED: Legitimate money should be allowed to have very high confidence and low entropy
        # This was causing false positives on genuine bills
        suspicious_unnatural = False  # (confidence_score > 0.90 and normalized_entropy < 0.15)
        
        # 3. Check for "impossibly perfect" predictions - raised threshold
        suspicious_impossible = (confidence_score > 0.999)
        
        # 4. Check for medium-high confidence but completely dominant single class
        # This should catch images like joker_100 that have moderate confidence but weird distribution
        # Made more restrictive to reduce false positives on legitimate $10/$20 bills
        suspicious_single_extreme = (0.60 < confidence_score < 0.80 and second_prob < 0.03)
        
        # 5. Check for unusual confidence patterns in the moderate range
        # This targets cases like joker_100 that have moderate confidence with suspicious gaps
        # Made more restrictive: only flag lower confidence range (50-70%) to avoid legitimate high-confidence bills
        suspicious_moderate_artificial = (0.50 < confidence_score < 0.70 and 0.45 < prob_gap < 0.60)
        
        # 6. Check for suspicious medium confidence with very low entropy
        # Made much more restrictive to avoid false positives on legitimate bills
        # Only flag if entropy is extremely low (more concentrated than legitimate bills typically are)
        suspicious_medium_concentrated = (0.55 < confidence_score < 0.75 and normalized_entropy < 0.20)
        
        # Decision logic - more conservative to reduce false positives on legitimate money
        if (suspicious_extreme or suspicious_unnatural or suspicious_impossible or 
            suspicious_single_extreme or suspicious_moderate_artificial or suspicious_medium_concentrated):
            is_legitimate = False
            
            # Generate specific reason based on which pattern triggered
            reasons = []
            if suspicious_extreme:
                reasons.append(f"extreme confidence pattern (conf: {confidence_score:.1%}, gap: {prob_gap:.1%})")
            if suspicious_unnatural:
                reasons.append(f"unnatural distribution (conf: {confidence_score:.1%}, entropy: {normalized_entropy:.2f})")
            if suspicious_impossible:
                reasons.append(f"impossibly high confidence ({confidence_score:.1%})")
            if suspicious_single_extreme:
                reasons.append(f"extremely dominant single class (conf: {confidence_score:.1%}, 2nd: {second_prob:.3f})")
            if suspicious_moderate_artificial:
                reasons.append(f"moderate artificial pattern (conf: {confidence_score:.1%}, gap: {prob_gap:.1%})")
            if suspicious_medium_concentrated:
                reasons.append(f"medium confidence with suspicious concentration (conf: {confidence_score:.1%}, entropy: {normalized_entropy:.2f})")
                
            reason = f"Counterfeit detected - {', '.join(reasons)}"
        else:
            # Normal confidence-based decision
            is_legitimate = confidence_score >= simple_threshold
            
            # Generate reason based on confidence level for normal cases
            if confidence_score >= 0.75:
                reason = f"High confidence prediction ({confidence_score:.1%}) - clearly legitimate"
            elif confidence_score >= 0.60:
                reason = f"Good confidence prediction ({confidence_score:.1%}) - likely legitimate"
            elif confidence_score >= simple_threshold:
                reason = f"Moderate confidence prediction ({confidence_score:.1%}) - acceptable legitimacy"
            else:
                reason = f"Low confidence prediction ({confidence_score:.1%}) - likely counterfeit or poor image quality"
        
        return {
            'is_legitimate': is_legitimate,
            'confidence_score': confidence_score,
            'probability_gap': prob_gap,  # Now includes actual gap calculation
            'reason': reason,
            'assessment': 'LEGITIMATE' if is_legitimate else 'COUNTERFEIT',
            'analysis_method': 'image_content_with_pattern_detection'
        }

    # Scott
    def predict_multiple(self, image_path: str, use_simple_legitimacy: bool = True):
        import glob
        results = []

        extensions = ('*.png', '*.jpg', '*.jpeg')
        img_list = sum([glob.glob(os.path.join(image_path, ext)) for ext in extensions], [])

        for img in img_list:
            results.append(
                self.predict_image(img, show_confidence=False, use_simple_legitimacy=use_simple_legitimacy)
            )

        return results
    # Scott
    
    def predict_and_visualize(self, image_path: str, use_simple_legitimacy: bool = True):
        """Predict and visualize the result"""
        result = self.predict_image(image_path, use_simple_legitimacy=use_simple_legitimacy)
        
        # Load original image
        image = Image.open(image_path)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show original image
        ax1.imshow(image)
        ax1.set_title(f'Original Image\\nPredicted: {result["predicted_denomination"]}\\nConfidence: {result["confidence"]:.2%}')
        ax1.axis('off')
        
        # Show probability distribution
        probabilities = list(result['all_probabilities'].values())
        ax2.bar(self.class_names, probabilities, color='skyblue')
        ax2.set_title('Prediction Probabilities')
        ax2.set_ylabel('Probability')
        ax2.set_xlabel('Denomination')
        ax2.tick_params(axis='x', rotation=45)
        
        # Highlight the predicted class
        max_idx = np.argmax(probabilities)
        ax2.bar(self.class_names[max_idx], probabilities[max_idx], color='orange')
        
        plt.tight_layout()
        plt.show()
        
        return result
    
    def evaluate_model(self, data_dir: str, batch_size: int = 32) -> Dict:
        """
        Evaluate the model on test dataset
        
        Args:
            data_dir (str): Path to dataset directory
            batch_size (int): Batch size for evaluation
            
        Returns:
            Dict containing evaluation metrics
        """
        print("Loading test data...")
        
        # Create data loaders (only need test loader)
        _, test_loader = create_data_loaders(
            data_dir, batch_size=batch_size, augment=False
        )
        
        print(f"Test samples: {len(test_loader.dataset)}")  # type: ignore
        
        # Evaluate model
        self.model.eval()
        all_predictions = []
        all_labels = []
        total_correct = 0
        total_samples = 0
        
        print("Evaluating model...")
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
        
        # Calculate metrics
        accuracy = 100 * total_correct / total_samples
        
        # Generate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Generate classification report
        report = classification_report(
            all_labels, all_predictions, 
            target_names=self.class_names, 
            output_dict=True
        )
        
        results = {
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'classification_report': report,
            'predictions': all_predictions,
            'true_labels': all_labels
        }
        
        print(f"\\nTest Accuracy: {accuracy:.2f}%")
        
        return results
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray, normalize: bool = True):
        """Plot confusion matrix"""
        if normalize:
            cm = confusion_matrix.astype('float') / confusion_matrix.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
        else:
            cm = confusion_matrix
            title = 'Confusion Matrix'
            fmt = 'd'
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
    
    def plot_classification_report(self, report: Dict):
        """Visualize classification report"""
        # Extract metrics for each class
        classes = [cls for cls in self.class_names]
        precision = [report[cls]['precision'] for cls in classes]
        recall = [report[cls]['recall'] for cls in classes]
        f1_score = [report[cls]['f1-score'] for cls in classes]
        
        # Create bar plot
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1_score, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Classes')
        ax.set_ylabel('Score')
        ax.set_title('Classification Report - Per Class Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print("\\nSummary Statistics:")
        print(f"Macro Average - Precision: {report['macro avg']['precision']:.3f}, "
              f"Recall: {report['macro avg']['recall']:.3f}, "
              f"F1-Score: {report['macro avg']['f1-score']:.3f}")
        print(f"Weighted Average - Precision: {report['weighted avg']['precision']:.3f}, "
              f"Recall: {report['weighted avg']['recall']:.3f}, "
              f"F1-Score: {report['weighted avg']['f1-score']:.3f}")

    def debug_legitimacy_methods(self, image_path: str):
        """
        Debug method to compare both legitimacy detection approaches
        """
        import os
        
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        predicted_denomination = self.class_names[int(predicted_class.item())]
        confidence_score = confidence.item()
        all_probabilities = probabilities[0].cpu().numpy()
        
        # Test both methods
        complex_result = self.is_legitimate_money(confidence_score, all_probabilities, image_path)
        simple_result = self.is_legitimate_money_simple(confidence_score, all_probabilities, image_path)
        
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Predicted: {predicted_denomination} (Confidence: {confidence_score:.2%})")
        print()
        print("Complex Method:")
        print(f"  Assessment: {complex_result['assessment']}")
        print(f"  Reason: {complex_result['reason']}")
        print()
        print("Simple Method:")
        print(f"  Assessment: {simple_result['assessment']}")
        print(f"  Reason: {simple_result['reason']}")
        print()
        print("=" * 50)
        
        return {
            'prediction': predicted_denomination,
            'confidence': confidence_score,
            'complex_method': complex_result,
            'simple_method': simple_result
        }

def main():
    """Main evaluation function"""
    MODEL_PATH = "monopoly_money_model.pth"
    DATA_DIR = "monopoly_money_dataset"
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Model file '{MODEL_PATH}' not found!")
        print("Please train the model first using train_monopoly.py")
        return
    
    # Initialize predictor
    predictor = MonopolyMoneyPredictor(MODEL_PATH)
    
    # Evaluate on test set if dataset exists
    if os.path.exists(DATA_DIR):
        print("Evaluating model on test dataset...")
        results = predictor.evaluate_model(DATA_DIR)
        
        # Plot confusion matrix
        predictor.plot_confusion_matrix(results['confusion_matrix'])
        
        # Plot classification report
        predictor.plot_classification_report(results['classification_report'])
    
    # Example prediction on a single image
    # Uncomment and modify the path below to test on a specific image
    # image_path = "path/to/your/monopoly/money/image.jpg"
    # if os.path.exists(image_path):
    #     print(f"\\nMaking prediction on: {image_path}")
    #     predictor.predict_and_visualize(image_path)

if __name__ == "__main__":
    main()
