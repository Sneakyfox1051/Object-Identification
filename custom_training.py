"""
Custom Dataset Training Module for YOLOv8
Supports training on custom datasets with data augmentation and validation
"""

import os
import yaml
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from ultralytics import YOLO
import torch

# Fix for PyTorch 2.6+ weights_only security feature
try:
    import ultralytics.nn.tasks
    safe_classes = [
        ultralytics.nn.tasks.DetectionModel,
        torch.nn.modules.container.Sequential,
        torch.nn.modules.conv.Conv2d,
        torch.nn.modules.batchnorm.BatchNorm2d,
        torch.nn.modules.activation.SiLU,
        torch.nn.modules.activation.ReLU,
        torch.nn.modules.pooling.MaxPool2d,
        torch.nn.modules.upsampling.Upsample,
    ]
    torch.serialization.add_safe_globals(safe_classes)
except (ImportError, AttributeError):
    pass

class CustomDatasetTrainer:
    """Custom dataset trainer for YOLOv8 models."""
    
    def __init__(self, dataset_path: str, model_size: str = 'n'):
        """
        Initialize custom dataset trainer.
        
        Args:
            dataset_path: Path to custom dataset
            model_size: YOLOv8 model size ('n', 's', 'm', 'l', 'x')
        """
        self.dataset_path = Path(dataset_path)
        self.model_size = model_size
        self.model_name = f"yolov8{model_size}.pt"
        
        # Training configuration
        self.config = {
            'epochs': 100,
            'batch_size': 16,
            'imgsz': 640,
            'patience': 50,
            'save_period': 10,
            'device': 'auto',
            'workers': 8,
            'project': 'custom_training',
            'name': f'yolov8{model_size}_custom'
        }
        
        logging.info(f"CustomDatasetTrainer initialized")
        logging.info(f"Dataset path: {dataset_path}")
        logging.info(f"Model: {self.model_name}")
    
    def prepare_dataset(self, train_split: float = 0.8, val_split: float = 0.1, 
                       test_split: float = 0.1) -> bool:
        """
        Prepare dataset for YOLOv8 training format.
        
        Args:
            train_split: Fraction of data for training
            val_split: Fraction of data for validation
            test_split: Fraction of data for testing
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Check if dataset exists
            if not self.dataset_path.exists():
                logging.error(f"Dataset path does not exist: {self.dataset_path}")
                return False
            
            # Create YOLO format directory structure
            yolo_dataset_path = self.dataset_path / "yolo_format"
            yolo_dataset_path.mkdir(exist_ok=True)
            
            # Create subdirectories
            for split in ['train', 'val', 'test']:
                (yolo_dataset_path / split / 'images').mkdir(parents=True, exist_ok=True)
                (yolo_dataset_path / split / 'labels').mkdir(parents=True, exist_ok=True)
            
            # Process dataset based on format
            if self._is_yolo_format():
                logging.info("Dataset is already in YOLO format")
                return self._split_yolo_dataset(yolo_dataset_path, train_split, val_split, test_split)
            elif self._is_coco_format():
                logging.info("Converting COCO format to YOLO format")
                return self._convert_coco_to_yolo(yolo_dataset_path, train_split, val_split, test_split)
            else:
                logging.error("Unsupported dataset format. Please provide YOLO or COCO format.")
                return False
                
        except Exception as e:
            logging.error(f"Error preparing dataset: {e}")
            return False
    
    def _is_yolo_format(self) -> bool:
        """Check if dataset is in YOLO format."""
        # Look for images and labels directories
        images_dir = self.dataset_path / "images"
        labels_dir = self.dataset_path / "labels"
        
        return images_dir.exists() and labels_dir.exists()
    
    def _is_coco_format(self) -> bool:
        """Check if dataset is in COCO format."""
        # Look for COCO annotation file
        annotation_files = list(self.dataset_path.glob("*.json"))
        return len(annotation_files) > 0
    
    def _split_yolo_dataset(self, output_path: Path, train_split: float, 
                           val_split: float, test_split: float) -> bool:
        """Split YOLO format dataset into train/val/test."""
        try:
            import random
            random.seed(42)
            
            images_dir = self.dataset_path / "images"
            labels_dir = self.dataset_path / "labels"
            
            # Get all image files
            image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
            random.shuffle(image_files)
            
            # Calculate split indices
            total_images = len(image_files)
            train_end = int(total_images * train_split)
            val_end = train_end + int(total_images * val_split)
            
            # Split files
            train_files = image_files[:train_end]
            val_files = image_files[train_end:val_end]
            test_files = image_files[val_end:]
            
            # Copy files to respective directories
            for split, files in [('train', train_files), ('val', val_files), ('test', test_files)]:
                for img_file in files:
                    # Copy image
                    dst_img = output_path / split / 'images' / img_file.name
                    shutil.copy2(img_file, dst_img)
                    
                    # Copy corresponding label
                    label_file = labels_dir / (img_file.stem + '.txt')
                    if label_file.exists():
                        dst_label = output_path / split / 'labels' / label_file.name
                        shutil.copy2(label_file, dst_label)
            
            # Create dataset.yaml
            self._create_dataset_yaml(output_path)
            
            logging.info(f"Dataset split completed: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
            return True
            
        except Exception as e:
            logging.error(f"Error splitting dataset: {e}")
            return False
    
    def _convert_coco_to_yolo(self, output_path: Path, train_split: float, 
                             val_split: float, test_split: float) -> bool:
        """Convert COCO format to YOLO format."""
        try:
            import json
            from pycocotools.coco import COCO
            
            # Find annotation file
            annotation_files = list(self.dataset_path.glob("*.json"))
            if not annotation_files:
                logging.error("No COCO annotation file found")
                return False
            
            coco_file = annotation_files[0]
            coco = COCO(coco_file)
            
            # Get category information
            categories = coco.loadCats(coco.getCatIds())
            category_id_to_name = {cat['id']: cat['name'] for cat in categories}
            
            # Get all image IDs
            img_ids = coco.getImgIds()
            random.shuffle(img_ids)
            
            # Calculate split indices
            total_images = len(img_ids)
            train_end = int(total_images * train_split)
            val_end = train_end + int(total_images * val_split)
            
            # Split image IDs
            train_ids = img_ids[:train_end]
            val_ids = img_ids[train_end:val_end]
            test_ids = img_ids[val_end:]
            
            # Process each split
            for split, img_ids_split in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
                self._process_coco_split(coco, img_ids_split, output_path / split, category_id_to_name)
            
            # Create dataset.yaml
            self._create_dataset_yaml(output_path, list(category_id_to_name.values()))
            
            logging.info("COCO to YOLO conversion completed")
            return True
            
        except Exception as e:
            logging.error(f"Error converting COCO to YOLO: {e}")
            return False
    
    def _process_coco_split(self, coco, img_ids: List[int], output_dir: Path, 
                           category_id_to_name: Dict[int, str]):
        """Process a single split of COCO dataset."""
        import json
        import random
        
        random.seed(42)
        
        for img_id in img_ids:
            # Load image info
            img_info = coco.loadImgs(img_id)[0]
            img_width = img_info['width']
            img_height = img_info['height']
            
            # Copy image file
            img_path = self.dataset_path / img_info['file_name']
            if img_path.exists():
                dst_img = output_dir / 'images' / img_path.name
                shutil.copy2(img_path, dst_img)
                
                # Get annotations for this image
                ann_ids = coco.getAnnIds(imgIds=img_id)
                annotations = coco.loadAnns(ann_ids)
                
                # Convert annotations to YOLO format
                yolo_annotations = []
                for ann in annotations:
                    if ann['area'] > 0:  # Skip invalid annotations
                        # Convert COCO bbox to YOLO format
                        x, y, w, h = ann['bbox']
                        x_center = (x + w / 2) / img_width
                        y_center = (y + h / 2) / img_height
                        width = w / img_width
                        height = h / img_height
                        
                        # Get category ID (0-based for YOLO)
                        category_id = ann['category_id'] - 1  # COCO is 1-based, YOLO is 0-based
                        
                        yolo_annotations.append(f"{category_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                
                # Save YOLO annotation file
                label_file = output_dir / 'labels' / (img_path.stem + '.txt')
                with open(label_file, 'w') as f:
                    f.write('\n'.join(yolo_annotations))
    
    def _create_dataset_yaml(self, output_path: Path, class_names: List[str] = None):
        """Create dataset.yaml file for YOLO training."""
        if class_names is None:
            # Default COCO classes
            class_names = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
                'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
                'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
                'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
                'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
                'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
                'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
                'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
                'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
                'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
                'toothbrush'
            ]
        
        dataset_config = {
            'path': str(output_path.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(class_names),
            'names': class_names
        }
        
        yaml_path = output_path / 'dataset.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(dataset_config, f, default_flow_style=False)
        
        logging.info(f"Dataset configuration saved: {yaml_path}")
    
    def train(self, custom_config: Dict = None) -> bool:
        """
        Train YOLOv8 model on custom dataset.
        
        Args:
            custom_config: Custom training configuration
            
        Returns:
            True if training successful, False otherwise
        """
        try:
            # Update config with custom parameters
            if custom_config:
                self.config.update(custom_config)
            
            # Load model
            model = YOLO(self.model_name)
            
            # Find dataset.yaml
            dataset_yaml = self.dataset_path / "yolo_format" / "dataset.yaml"
            if not dataset_yaml.exists():
                logging.error(f"Dataset configuration not found: {dataset_yaml}")
                return False
            
            # Start training
            logging.info("Starting training...")
            logging.info(f"Configuration: {self.config}")
            
            results = model.train(
                data=str(dataset_yaml),
                epochs=self.config['epochs'],
                batch=self.config['batch_size'],
                imgsz=self.config['imgsz'],
                patience=self.config['patience'],
                save_period=self.config['save_period'],
                device=self.config['device'],
                workers=self.config['workers'],
                project=self.config['project'],
                name=self.config['name']
            )
            
            logging.info("Training completed successfully")
            return True
            
        except Exception as e:
            logging.error(f"Training failed: {e}")
            return False
    
    def validate_model(self, model_path: str) -> Dict:
        """
        Validate trained model on test set.
        
        Args:
            model_path: Path to trained model
            
        Returns:
            Validation metrics dictionary
        """
        try:
            model = YOLO(model_path)
            dataset_yaml = self.dataset_path / "yolo_format" / "dataset.yaml"
            
            # Run validation
            results = model.val(data=str(dataset_yaml))
            
            # Extract metrics
            metrics = {
                'mAP50': results.box.map50,
                'mAP50-95': results.box.map,
                'precision': results.box.mp,
                'recall': results.box.mr,
                'f1': 2 * (results.box.mp * results.box.mr) / (results.box.mp + results.box.mr)
            }
            
            logging.info(f"Validation metrics: {metrics}")
            return metrics
            
        except Exception as e:
            logging.error(f"Validation failed: {e}")
            return {}
