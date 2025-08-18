# models/distributed/resnet50.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Subset # Needed for subsetting
import torchvision.datasets as datasets # Needed for CIFAR10
import torchvision.transforms as transforms # Needed for data augmentation/prep

# from utils.distributed_utils import # No specific imports needed here, use trainer
from utils.distributed_utils import is_main_process # For prints
from utils.distributed_trainer import DistributedTrainer # Import trainer

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed

# Remove @power_meter.measure_power decorator
# Change function signature
# def train_resnet50_distributed(rank, world_size, config): # Old signature
def run_resnet50_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup ResNet50 training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode

    if is_main_process(rank):
         print(f"Rank {rank}: Running ResNet50 benchmark with precision {precision_mode}")


    # Prepare dataset with augmentation
    img_size = config.get('img_size', 224)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(img_size, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), # CIFAR-10 mean/std
    ])

    # Dataset name from config
    dataset_name = config.get('dataset', 'cifar10')
    if dataset_name == 'cifar10':
        train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    else:
         raise ValueError(f"Unsupported dataset for ResNet50: {dataset_name}")

    # Apply subsetting
    train_subset_size = config.get('train_subset_size')
    if train_subset_size is not None:
         train_dataset = Subset(train_dataset, range(min(train_subset_size, len(train_dataset))))
         if is_main_process(rank):
              print(f"Using a subset of {len(train_dataset)} samples.")
    else:
         if is_main_process(rank):
              print(f"Using full dataset ({len(train_dataset)} samples).")

    # Create distributed data loader
    batch_size = config.get('batch_size') # Per-GPU batch size
    num_workers = config.get('num_workers', 4)
    train_loader, sampler = trainer.prepare_dataloader(
        train_dataset,
        batch_size,
        num_workers=num_workers,
        seed=config.get('seed', 42)
    )

    # Model setup
    # Using default weights=None (from scratch/random init)
    weights_enum = None # Or models.ResNet50_Weights.IMAGENET1K_V1 if finetuning

    model = models.resnet50(weights=weights_enum)

    # Modify head for the number of dataset classes
    num_classes = config.get('num_classes', 10) # Default 10 for CIFAR10
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)

    # Convert to distributed model
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()

    # Optimizer based on config (ResNet often uses SGD)
    optimizer_type = config.get('optimizer', 'SGD')
    base_lr = config.get('lr', 0.1)
    weight_decay = config.get('weight_decay', 1e-4) # Add weight decay

    if optimizer_type == 'SGD':
         optimizer = optim.SGD(
             model.parameters(),
             lr=base_lr,
             momentum=config.get('momentum', 0.9),
             weight_decay=weight_decay
         )
    elif optimizer_type == 'AdamW':
          optimizer = optim.AdamW(
              model.parameters(),
              lr=base_lr,
              weight_decay=weight_decay,
              betas=config.get('betas', (0.9, 0.999)),
              eps=config.get('adam_epsilon', 1e-8)
          )
    else:
         raise ValueError(f"Unsupported optimizer type: {optimizer_type}")


    # Create learning rate scheduler
    scheduler = None
    max_epochs = config.get('max_epochs')
    sched_type = config.get('scheduler')

    # Note: Warm-up scheduler logic can be separate or integrated into main scheduler if complex.
    # For CosineAnnealing, MultiStep, Expo - they often start from initial LR.
    # A separate warm-up could modify the scheduler LR before starting epochs.
    # For this benchmark, let's rely on LR value at each epoch/step determined by the main scheduler type.
    # Original config had warmup_epochs for ResNet, suggesting a ramp-up needed.
    # Simplest way is to handle LR scheduling entirely within the scheduler instance chosen.
    # CosineAnnealingLR can start at initial LR and anneal. OneCycleLR includes warmup.
    # If a specific *linear warmup* is needed before Cosine/Step, it's more complex (needs custom combined scheduler).
    # Let's assume standard schedulers suffice unless specified otherwise.


    if sched_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs # T_max usually corresponds to max epochs
        )
    elif sched_type == 'step':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=config.get('milestones', [int(max_epochs*0.3), int(max_epochs*0.6), int(max_epochs*0.8)]),
            gamma=config.get('gamma', 0.1)
        )
    elif sched_type == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=config.get('gamma', 0.95)
        )
    elif sched_type == 'onecycle':
         total_steps = len(train_loader) * max_epochs // config.get('gradient_accumulation_steps', 1)
         scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.get('max_lr', base_lr * 10),
            total_steps=total_steps
         )
    elif sched_type == 'reduceonplateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config.get('scheduler_mode', 'min'),
            factor=config.get('scheduler_factor', 0.1),
            patience=config.get('scheduler_patience', 10),
            verbose=True
        )
    elif sched_type is not None:
         raise ValueError(f"Unsupported scheduler type: {sched_type}")

    # Run distributed training using the generic train method
    result_file = trainer.train(
        model_name=model,
        train_loader=train_loader,
        criterion=criterion, # Pass the loss function
        optimizer=optimizer,
        config=config,
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=False
        # Grad norm handled by trainer using config['max_grad_norm']
    )

    return result_file