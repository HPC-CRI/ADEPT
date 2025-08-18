# utils/data_utils.py
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from PIL import Image
import numpy as np
import os
from pycocotools.coco import COCO
from torch.utils.data import Dataset
import cv2

def get_cifar10(batch_size, img_size=224):
    """Get CIFAR-10 dataset with resizing to match model input requirements"""
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    
    # For quick benchmarking, use only 20% of the data
    train_size = int(0.2 * len(train_dataset))
    train_dataset = Subset(train_dataset, range(train_size))
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader

def get_wikitext2(batch_size, sequence_length=128):
    """Get a small text dataset for NLP models"""
    from torchvision.datasets import load_dataset
    
    # Load a small subset of WikiText-2
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1")
    
    # Tokenization would be model-specific, returning the raw dataset for now
    # We'd implement tokenization in the model-specific files
    
    return dataset

def get_coco_subset(batch_size, img_size=416):
    """Get a subset of COCO dataset for object detection"""
    # Get a data loader with 10000 images
    data_loader = get_coco_subset(batch_size=batch_size, img_size=img_size, subset_size=10000)

    return data_loader

def get_oxford_pets(batch_size, img_size=256):
    """Get Oxford-IIIT Pet Dataset for segmentation"""
    from torchvision.datasets import OxfordIIITPet
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    target_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    dataset = OxfordIIITPet(
        root='./data',
        split='trainval',
        target_types='segmentation',
        download=True,
        transform=transform,
        target_transform=target_transform
    )
    
    # Use a subset for quick benchmarking
    subset_size = min(1000, len(dataset))
    indices = np.random.choice(len(dataset), subset_size, replace=False)
    dataset = Subset(dataset, indices)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    return dataloader

def yolo_collate_fn(batch):
    """
    Custom collate function for YOLO dataset that handles variable-sized targets.
    """
    images = []
    targets = []
    img_ids = []
    
    for item in batch:
        images.append(item[0])
        targets.append(item[1])
        if len(item) > 2:
            img_ids.append(item[2])
    
    # Stack images as they should be the same size
    images = torch.stack(images, 0)
    
    # Return the targets as a list (not stacked)
    return images, targets, img_ids if img_ids else None

class COCODetectionDataset(Dataset):
    """COCO Detection Dataset class for YOLO training"""
    def __init__(self, coco_root, annFile, transform=None):
        self.coco_root = coco_root
        self.coco = COCO(annFile)
        self.ids = list(self.coco.imgs.keys())
        self.transform = transform
        
        # Get all classes
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.categories.sort(key=lambda x: x['id'])
        self.classes = {}
        for i, cat in enumerate(self.categories):
            self.classes[cat['id']] = i
        
        # Filter for usable images (only those with annotations)
        self.valid_ids = []
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            if len(ann_ids) > 0:
                self.valid_ids.append(img_id)
        
        self.ids = self.valid_ids
        
    def __getitem__(self, index):
        img_id = self.ids[index]
        
        # Load image
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.coco_root, img_info['file_name'])
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get annotations
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        # Bounding boxes and labels
        boxes = []
        labels = []
        
        for ann in anns:
            if ann['bbox'][2] > 0 and ann['bbox'][3] > 0:
                x, y, w, h = ann['bbox']
                # Convert to YOLO format (x_center, y_center, width, height), normalized
                x_center = (x + w/2) / img_info['width']
                y_center = (y + h/2) / img_info['height']
                w = w / img_info['width']
                h = h / img_info['height']
                
                # Get class index
                class_id = self.classes[ann['category_id']]
                
                boxes.append([x_center, y_center, w, h])
                labels.append(class_id)
        
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)
        
        # Combined targets
        targets = np.column_stack((labels, boxes))
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
        
        # For compatibility with the trainer, we only need to return img and targets
        # Return as PyTorch tensor
        targets_tensor = torch.tensor(targets, dtype=torch.float32)

        return img, targets_tensor
    
    def __len__(self):
        return len(self.ids)
    

