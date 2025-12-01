#!/usr/bin/env python3
"""
Custom Dataset Training Script
Train YOLOv8 on custom datasets with data augmentation and validation
"""

import argparse
import logging
from pathlib import Path
from custom_training import CustomDatasetTrainer
from utils import setup_logging, get_system_info

def main():
    """Main function for custom dataset training."""
    parser = argparse.ArgumentParser(description='Train YOLOv8 on Custom Dataset')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to custom dataset')
    parser.add_argument('--model', type=str, default='n',
                       choices=['n', 's', 'm', 'l', 'x'],
                       help='YOLOv8 model size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                       help='Batch size for training')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='Input image size')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device for training (cpu, cuda, auto)')
    parser.add_argument('--patience', type=int, default=50,
                       help='Early stopping patience')
    parser.add_argument('--train-split', type=float, default=0.8,
                       help='Training data split ratio')
    parser.add_argument('--val-split', type=float, default=0.1,
                       help='Validation data split ratio')
    parser.add_argument('--test-split', type=float, default=0.1,
                       help='Test data split ratio')
    parser.add_argument('--output', type=str, default='training_output',
                       help='Output directory for training results')
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Print system info
    system_info = get_system_info()
    logging.info(f"System Info: {system_info}")
    
    print("🚀 Starting Custom Dataset Training")
    print("=" * 50)
    print(f"Dataset: {args.dataset}")
    print(f"Model: YOLOv8{args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Image Size: {args.imgsz}")
    print(f"Device: {args.device}")
    print("=" * 50)
    
    try:
        # Initialize trainer
        trainer = CustomDatasetTrainer(
            dataset_path=args.dataset,
            model_size=args.model
        )
        
        # Prepare dataset
        print("📊 Preparing dataset...")
        if not trainer.prepare_dataset(
            train_split=args.train_split,
            val_split=args.val_split,
            test_split=args.test_split
        ):
            print("❌ Dataset preparation failed")
            return
        
        print("✅ Dataset prepared successfully")
        
        # Configure training parameters
        training_config = {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'imgsz': args.imgsz,
            'device': args.device,
            'patience': args.patience,
            'project': args.output
        }
        
        # Start training
        print("🏋️ Starting training...")
        if trainer.train(custom_config=training_config):
            print("✅ Training completed successfully")
            
            # Validate model
            print("🔍 Validating model...")
            model_path = Path(args.output) / f"yolov8{args.model}_custom" / "weights" / "best.pt"
            if model_path.exists():
                metrics = trainer.validate_model(str(model_path))
                if metrics:
                    print("📈 Validation Metrics:")
                    for metric, value in metrics.items():
                        print(f"   {metric}: {value:.4f}")
            else:
                print("⚠️  Model weights not found for validation")
        else:
            print("❌ Training failed")
    
    except KeyboardInterrupt:
        print("\n⏹️  Training stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        logging.error(f"Training error: {e}")
    finally:
        print("🏁 Training session complete")

if __name__ == "__main__":
    main()
