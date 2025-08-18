import os
import random
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CocoDetection
from torchvision import transforms
from pycocotools.coco import COCO
import requests
import zipfile
import io
from PIL import Image
import numpy as np

class COCOSubsetDataset(Dataset):
    def __init__(self, root_dir, annotation_file, subset_size=5000, img_size=416, transform=None):
        """
        Args:
            root_dir (string): Directory with all the images
            annotation_file (string): Path to COCO annotation file
            subset_size (int): Number of images to include in the subset
            img_size (int): Size to resize images to
            transform (callable, optional): Optional transform to be applied on a sample
        """
        self.coco = COCO(annotation_file)
        self.root_dir = root_dir
        self.img_size = img_size
        self.transform = transform
        
        # Get all image ids
        self.image_ids = list(self.coco.imgs.keys())
        
        # Select a random subset of images
        if subset_size < len(self.image_ids):
            self.image_ids = random.sample(self.image_ids, subset_size)
        
        # Filter out images without annotations
        self.image_ids = [img_id for img_id in self.image_ids 
                          if len(self.coco.getAnnIds(imgIds=img_id, iscrowd=False)) > 0]
        
        # COCO dataset has 80 classes (background excluded)
        self.num_classes = 80
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        """
        Returns:
            image (torch.Tensor): Processed image tensor
            targets (dict): Dictionary containing:
                - boxes (torch.Tensor): Bounding boxes in [x1, y1, x2, y2] format
                - labels (torch.Tensor): Class labels
                - image_id (int): COCO image ID
        """
        img_id = self.image_ids[idx]
        
        # Load image
        img_info = self.coco.loadImgs(img_id)[0]
        image_path = os.path.join(self.root_dir, img_info['file_name'])
        image = Image.open(image_path).convert('RGB')
        
        # Get original dimensions
        width, height = image.size

        # Load annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=False)
        annotations = self.coco.loadAnns(ann_ids)
        
        # Extract bounding boxes and labels
        boxes = []
        labels = []
        
        for ann in annotations:
            # Skip annotations with invalid boxes
            if ann['bbox'][2] <= 0 or ann['bbox'][3] <= 0:
                continue
            
            # COCO bbox format: [x, y, width, height]
            # Convert to [x1, y1, x2, y2] format
            x1 = ann['bbox'][0]
            y1 = ann['bbox'][1]
            x2 = x1 + ann['bbox'][2]
            y2 = y1 + ann['bbox'][3]
            
            # Ensure box is within image boundaries
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)
            
            # Skip invalid boxes
            if x2 <= x1 or y2 <= y1:
                continue
            
            boxes.append([x1, y1, x2, y2])
            # COCO classes start from 1, but we want 0-indexed
            labels.append(ann['category_id'] - 1)
        
        # Handle case with no valid boxes
        if not boxes:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0), dtype=torch.int64)
            return self._process_image(image), {'boxes': boxes, 'labels': labels, 'image_id': img_id}
        
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Resize image and adjust bounding boxes
        resized_image, resized_boxes = self._resize(image, boxes)
        
        # Apply additional transforms if specified
        if self.transform:
            resized_image = self.transform(resized_image)
        else:
            resized_image = transforms.ToTensor()(resized_image)
        
        # Normalize to [0, 1]
        if resized_image.max() > 1:
            resized_image = resized_image / 255.0
        
        targets = {
            'boxes': resized_boxes,
            'labels': labels,
            'image_id': img_id
        }
        
        return resized_image, targets
    
    def _resize(self, image, boxes):
        """Resize image and adjust bounding boxes"""
        # Get original dimensions
        width, height = image.size
        
        # Resize image
        resized_image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        
        # Adjust bounding boxes
        if boxes.shape[0] > 0:
            # Calculate scaling factors
            w_scale = self.img_size / width
            h_scale = self.img_size / height
            
            # Apply scaling
            boxes[:, 0] *= w_scale  # x1
            boxes[:, 1] *= h_scale  # y1
            boxes[:, 2] *= w_scale  # x2
            boxes[:, 3] *= h_scale  # y2
        
        return resized_image, boxes
    
    def _process_image(self, image):
        """Process image for model input"""
        # Resize
        resized_image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        
        # Convert to tensor
        tensor_image = transforms.ToTensor()(resized_image)
        
        # Normalize to [0, 1]
        if tensor_image.max() > 1:
            tensor_image = tensor_image / 255.0
            
        return tensor_image


def download_coco_dataset(base_dir="./data"):
    """Download COCO dataset if not present"""
    # Create directory if it doesn't exist
    os.makedirs(base_dir, exist_ok=True)
    
    # Check if dataset already exists
    coco_dir = os.path.join(base_dir, "coco")
    if os.path.exists(coco_dir) and os.path.exists(os.path.join(coco_dir, "annotations")):
        print("COCO dataset already downloaded.")
        return coco_dir
    
    # Create COCO directory
    os.makedirs(coco_dir, exist_ok=True)
    
    # Download 2017 validation images (smaller than training set)
    val_images_url = "http://images.cocodataset.org/zips/val2017.zip"
    annotations_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    
    print("Downloading COCO validation images...")
    response = requests.get(val_images_url, stream=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(coco_dir)
    
    print("Downloading COCO annotations...")
    response = requests.get(annotations_url, stream=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(coco_dir)
    
    print("COCO dataset downloaded successfully.")
    return coco_dir


def get_coco_subset(batch_size=16, img_size=416, subset_size=5000, num_workers=4):
    """
    Get a subset of COCO dataset for object detection
    
    Args:
        batch_size (int): Batch size for the data loader
        img_size (int): Size to resize images to
        subset_size (int): Number of images to include in the subset
        num_workers (int): Number of workers for data loading
    
    Returns:
        DataLoader: PyTorch DataLoader for the COCO subset
    """
    # Download dataset if not present
    coco_dir = download_coco_dataset()
    
    # Define paths
    images_dir = os.path.join(coco_dir, "val2017")
    annotation_file = os.path.join(coco_dir, "annotations", "instances_val2017.json")
    
    # Create dataset
    dataset = COCOSubsetDataset(
        root_dir=images_dir,
        annotation_file=annotation_file,
        subset_size=subset_size,
        img_size=img_size
    )
    
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn  # Custom collate function to handle variable-sized data
    )
    
    print(f"Created COCO subset with {len(dataset)} images")
    return dataset


def collate_fn(batch):
    """
    Custom collate function for YOLO dataset with variable-sized targets.
    """
    images = torch.stack([item['images'] for item in batch])
    # Don't stack targets - keep them as a list
    targets = [item['targets'] for item in batch]
    
    return {'images': images, 'targets': targets}


# Example usage
if __name__ == "__main__":
    data_loader = get_coco_subset(batch_size=4, img_size=416, subset_size=100)
    
    # Print dataset information
    for images, targets in data_loader:
        print(f"Batch size: {images.shape[0]}")
        print(f"Image shape: {images.shape}")
        print(f"Number of objects in first image: {len(targets[0]['boxes'])}")
        break