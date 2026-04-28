
"""
Monopoly Money Classification - Main Demo Script

This script provides a complete pipeline for monopoly money classification:
1. Dataset preparation
2. Model training
3. Model evaluation
4. Individual image prediction
5. Multiple image predictions
"""

import os
import sys
from pathlib import Path
import math

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_utils import create_sample_dataset_structure, visualize_dataset, create_data_loaders
from train_monopoly import MonopolyMoneyTrainer
from evaluate_monopoly import MonopolyMoneyPredictor

def prepare_dataset(data_dir: str):
    """Prepare the dataset structure"""
    print("Creating dataset structure...")
    create_sample_dataset_structure(data_dir)
    
    print(f"\\nDataset structure created at: {data_dir}")
    print("\\nNext steps:")
    print("1. Collect monopoly money images for each denomination")
    print("2. Place 80% of images in the 'train' folders")
    print("3. Place 20% of images in the 'test' folders")
    print("4. Ensure you have at least 50-100 images per denomination for good results")
    
def train_model(data_dir: str, model_path: str, epochs: int = 50, batch_size: int = 32):
    """Train the monopoly money classification model"""
    print(f'data_dir: {os.path.join(data_dir, 'train')}')
    if not os.path.exists(os.path.join(data_dir, 'train')):
        print(f"Training data not found in {data_dir}")
        print("Please run: python main_demo.py --mode prepare first")
        return
    
    print("Starting model training...")
    
    # Initialize trainer
    trainer = MonopolyMoneyTrainer(data_dir, model_path)
    
    # Prepare data
    trainer.prepare_data(batch_size=batch_size, augment=True)
    
    # Initialize model
    trainer.initialize_model(num_classes=7)
    
    # Setup training
    trainer.setup_training(learning_rate=0.001, weight_decay=1e-4, scheduler_type='plateau')
    
    # Train
    trainer.train(num_epochs=epochs, early_stopping_patience=10)
    
    # Plot results
    trainer.plot_training_history()
    
    print(f"\\nTraining completed! Model saved to: {model_path}")

def evaluate_model(model_path: str, data_dir: str):
    """Evaluate the trained model"""
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please train the model first using: python main_demo.py --mode train")
        return
    
    if not os.path.exists(os.path.join(data_dir, 'test')):
        print(f"Test data not found in {data_dir}")
        return
    
    print("Evaluating model...")
    
    # Initialize predictor
    predictor = MonopolyMoneyPredictor(model_path)
    
    # Evaluate on test set
    results = predictor.evaluate_model(data_dir)
    
    # Plot results
    predictor.plot_confusion_matrix(results['confusion_matrix'])
    predictor.plot_classification_report(results['classification_report'])

def predict_single_image(model_path: str, image_path: str):
    """Predict denomination of a single image"""
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please train the model first")
        return
    
    if not os.path.exists(image_path):
        print(f"Image file not found: {image_path}")
        return
    
    print(f"Making prediction on: {image_path}")
    
    # Initialize predictor
    predictor = MonopolyMoneyPredictor(model_path)
    
    # Make prediction with visualization
    result = predictor.predict_and_visualize(image_path)
    
    return result

totalprecent = 0
totalcount = 0

def predict_multiple_images(model_path: str, image_path: str):
    totalprecent = 0
    totalcount = 0
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please train the model first")
        return
    
    if not os.path.exists(image_path):
        print(f"Image path not found: {image_path}")
        return
    
    predictor = MonopolyMoneyPredictor(model_path)

    predictions = predictor.predict_multiple(image_path)

    for pred in predictions:
        # Debug: Check what we're getting from the predictor
        legitimacy = pred.get('legitimacy_assessment', {})
        
        # Fallback logic in case legitimacy assessment is missing
        if not legitimacy:
            print(f"⚠️  WARNING: No legitimacy assessment found for {pred['image_path']}")
            # Apply basic confidence-only fallback logic to match evaluate_monopoly.py threshold
            is_legitimate = pred["confidence"] > 0.50  # Lowered to match the 50% threshold
        else:
            is_legitimate = legitimacy.get('is_legitimate', pred["confidence"] > 0.50)
        
        result = pred["predicted_denomination"] if is_legitimate else "COUNTERFEIT"
        
        filename = pred["image_path"].split("\\")[-1]
        status_icon = "[OK]" if is_legitimate else "[COUNTERFEIT]"
        
        print(f'{status_icon} {filename:<20} -> {result:<12} (conf: {pred["confidence"]:.3f})')
        
        # Show assessment details if available
        if legitimacy:
            print(f'   Reason: {legitimacy["reason"]}')
            print(f'   Method: {legitimacy.get("analysis_method", "standard_confidence")}')
            totalprecent += pred["confidence"]
            totalcount += 1
        else:
            print(f'   Fallback logic applied - confidence threshold: {pred["confidence"]:.1%} > 50%')
        
        # Show top predictions for edge cases
        if not is_legitimate or pred["confidence"] < 0.7:
            top_probs = sorted(pred["all_probabilities"].items(), key=lambda x: x[1], reverse=True)[:2]
            print(f'   Top 2: {[(k, f"{v:.2f}") for k, v in top_probs]}')
        print()
    
    # print(totalprecent)
    # print(totalcount)
    print(f"Overall precentage: {totalprecent/totalcount}")
    

def debug_specific_image(model_path: str, image_path: str):
    """Debug a specific image to see detailed prediction information"""
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return
    
    if not os.path.exists(image_path):
        print(f"Image file not found: {image_path}")
        return
    
    predictor = MonopolyMoneyPredictor(model_path)
    
    # Get raw prediction with detailed output
    result = predictor.predict_image(image_path, show_confidence=True, use_simple_legitimacy=True)
    
    print(f"\n{'='*60}")
    print(f"DETAILED DEBUG for: {os.path.basename(image_path)}")
    print(f"{'='*60}")
    
    print(f"Predicted denomination: {result['predicted_denomination']}")
    print(f"Model confidence: {result['confidence']:.4f} ({result['confidence']:.2%})")
    
    # Show all class probabilities
    print(f"\nAll class probabilities:")
    for denom, prob in result['all_probabilities'].items():
        print(f"  {denom:<6}: {prob:.4f} ({prob:.2%})")
    
    # Show legitimacy assessment details
    legitimacy = result['legitimacy_assessment']
    print(f"\nLegitimacy Assessment:")
    print(f"  Decision: {legitimacy['assessment']}")
    print(f"  Is Legitimate: {legitimacy['is_legitimate']}")
    print(f"  Confidence Score: {legitimacy['confidence_score']:.4f}")
    print(f"  Reason: {legitimacy['reason']}")
    print(f"  Method: {legitimacy['analysis_method']}")
    
    # Calculate probability gap
    probs = list(result['all_probabilities'].values())
    sorted_probs = sorted(probs, reverse=True)
    prob_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else 1.0
    
    print(f"\nAdditional Analysis:")
    print(f"  Top probability: {sorted_probs[0]:.4f}")
    print(f"  Second highest: {sorted_probs[1]:.4f}")
    print(f"  Probability gap: {prob_gap:.4f}")
    
    # Calculate entropy for counterfeit detection analysis
    import numpy as np
    probs_array = np.array(list(probs))
    entropy = -sum(p * np.log(p + 1e-10) for p in probs_array if p > 0)
    max_entropy = np.log(len(probs_array))
    normalized_entropy = entropy / max_entropy
    
    print(f"\nPattern Detection Analysis:")
    print(f"  Entropy: {entropy:.4f} (normalized: {normalized_entropy:.4f})")
    print(f"  Max possible entropy: {max_entropy:.4f}")
    
    # Check for suspicious patterns (updated to match evaluate_monopoly.py thresholds)
    suspicious_extreme = False  # Disabled - legitimate money should have perfect predictions
    suspicious_unnatural = False  # Disabled - legitimate money should have low entropy
    suspicious_impossible = (result['confidence'] > 0.999)
    suspicious_single_extreme = (0.60 < result['confidence'] < 0.80 and sorted_probs[1] < 0.03)
    suspicious_moderate_artificial = (0.50 < result['confidence'] < 0.70 and 0.45 < prob_gap < 0.60)
    suspicious_medium_concentrated = (0.55 < result['confidence'] < 0.75 and normalized_entropy < 0.20)
    
    print(f"  Suspicious extreme: {suspicious_extreme} (DISABLED - legitimate money can have perfect predictions)")
    print(f"  Suspicious unnatural: {suspicious_unnatural} (DISABLED - legitimate money can have low entropy)")
    print(f"  Suspicious impossible: {suspicious_impossible} (conf > 99.9%)")
    print(f"  Suspicious single extreme: {suspicious_single_extreme} (60% < conf < 80% AND 2nd < 3%)")
    print(f"  Suspicious moderate artificial: {suspicious_moderate_artificial} (50% < conf < 70% AND gap 45-60%)")
    print(f"  Suspicious medium concentrated: {suspicious_medium_concentrated} (55% < conf < 75% AND entropy < 0.20)")
    
    # Show if ANY suspicious pattern is detected
    any_suspicious = any([suspicious_extreme, suspicious_unnatural, suspicious_impossible, 
                         suspicious_single_extreme, suspicious_moderate_artificial, suspicious_medium_concentrated])
    print(f"  ANY SUSPICIOUS PATTERN: {any_suspicious}")
    
    # Show actual values for debugging
    print(f"\nActual Values:")
    print(f"  Confidence: {result['confidence']:.3f} ({result['confidence']:.1%})")
    print(f"  Second highest: {sorted_probs[1]:.6f} ({sorted_probs[1]:.3%})")
    print(f"  Gap: {prob_gap:.3f} ({prob_gap:.1%})")
    print(f"  Entropy: {normalized_entropy:.3f}")
    
    # Test both legitimacy methods
    print(f"\nMethod Comparison:")
    import numpy as np
    probs_array = np.array(list(probs))
    simple_result = predictor.is_legitimate_money_simple(result['confidence'], 
                                                       probs_array, image_path)
    complex_result = predictor.is_legitimate_money(result['confidence'], 
                                                 probs_array, image_path)
    
    print(f"  Simple method: {simple_result['assessment']} - {simple_result['reason']}")
    print(f"  Complex method: {complex_result['assessment']} - {complex_result['reason']}")
    
    print(f"{'='*60}")

def demo_with_sample_data():
    """Create a demo with sample data structure"""
    print("=== Monopoly Money Classification Demo ===\\n")
    
    data_dir = "monopoly_money_dataset"
    model_path = "monopoly_money_model.pth"
    
    # Check current status
    has_dataset = os.path.exists(os.path.join(data_dir, 'train'))
    has_model = os.path.exists(model_path)
    
    print(f"Dataset exists: {'✓' if has_dataset else '✗'}")
    print(f"Trained model exists: {'✓' if has_model else '✗'}\\n")
    
    if not has_dataset:
        print("Setting up dataset structure...")
        prepare_dataset(data_dir)
        print("\\n" + "="*50)
        print("IMPORTANT: Add your monopoly money images to the created folders!")
        print("Then run this script again to train the model.")
        print("="*50)
        return
    
    # Count images in dataset
    train_count = count_images_in_dataset(os.path.join(data_dir, 'train'))
    test_count = count_images_in_dataset(os.path.join(data_dir, 'test'))
    
    print(f"Training images: {train_count}")
    print(f"Test images: {test_count}\\n")
    
    if train_count == 0:
        print("No training images found! Please add images to the dataset folders.")
        return
    
    if not has_model:
        print("No trained model found. Starting training...")
        train_model(data_dir, model_path, epochs=30, batch_size=16)  # Shorter training for demo
    
    if os.path.exists(model_path):
        print("\\nEvaluating model performance...")
        if test_count > 0:
            evaluate_model(model_path, data_dir)
        else:
            print("No test images found for evaluation.")

def count_images_in_dataset(dataset_path: str) -> int:
    """Count total images in a dataset directory"""
    if not os.path.exists(dataset_path):
        return 0
    
    count = 0
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}
    
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if Path(file).suffix.lower() in extensions:
                count += 1
    
    return count


def main():
    mode_map = {
        1: 'prepare',
        2: 'train',
        3: 'evaluate',
        4: 'predict',
        5: 'predict_multi',
        6: 'demo',
        7: 'debug'
    }

    print('Select mode\n1: prepare\n2: train\n3: evaluate\n4: predict\n5: predict_multi\n6: demo\n7: debug')

    response = int(input('mode: '))

    mode = mode_map.get(response)

    if mode == 'prepare':
        dataset = input('Enter path to dataset: ')

        dataset_path = os.path.join(
            os.path.dirname(__file__),
            dataset
        )

        prepare_dataset(dataset_path)
    elif mode == 'train':
        dataset = input('Enter path to dataset: ')
        model = input('Enter path to model: ')
        num_epochs = int(input('Enter number of epochs: '))
        batch_size = int(input('Enter batch size: '))

        dataset_path = os.path.join(
            os.path.dirname(__file__),
            dataset
        )

        model_path = os.path.join(
            os.path.dirname(__file__),
            model
        )

        train_model(dataset_path, model_path, num_epochs, batch_size)
    elif mode == 'evaluate':
        model = input('Enter path to model: ')

        model_path = os.path.join(
            os.path.dirname(__file__),
            model
        )

        dataset = input('Enter path to dataset: ')

        dataset_path = os.path.join(
            os.path.dirname(__file__),
            dataset
        )

        evaluate_model(model_path, dataset_path)
    elif mode == 'predict':
        model = input('Enter path to model: ')

        model_path = os.path.join(
            os.path.dirname(__file__),
            model
        )
        # print(model_path)

        image = input('Enter path to image: ')

        image_path = os.path.join(
            os.path.dirname(__file__),
            image
        )
        # print(image_path)
        # return

        predict_single_image(model_path, image_path)
    elif mode == 'predict_multi':
        model = input('Enter path to model: ')

        model_path = os.path.join(
            os.path.dirname(__file__),
            model
        )

        image = input('Enter path to images: ')

        image_path = os.path.join(
            os.path.dirname(__file__),
            image
        )

        predict_multiple_images(model_path, image_path)
    elif mode == 'demo':
        demo_with_sample_data()
    elif mode == 'debug':
        model = input('Enter path to model: ')

        model_path = os.path.join(
            os.path.dirname(__file__),
            model
        )

        image = input('Enter path to image: ')

        image_path = os.path.join(
            os.path.dirname(__file__),
            image
        )

        debug_specific_image(model_path, image_path)
        
print(totalcount)
print(round((totalprecent * 100), 0))

if __name__ == '__main__':
    '''
    training mode:
        dataset
        dataset/money_model.pth
        50
        32

    predict mode:
        dataset/money_model.pth
        dataset/predict/joker_100.png

    predict_multi mode:
        dataset/money_model.pth
        dataset/predict
        
    debug mode:
        dataset/money_model.pth
        dataset/predict/joker_100.png
    '''
    main()