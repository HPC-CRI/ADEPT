# models/distributed/efficientnet.py
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Subset # Needed for subsetting dataset
import torchvision.datasets as datasets # Needed for CIFAR10
import torchvision.transforms as transforms # Needed for data augmentation/prep

# from utils.distributed_utils import # No specific imports needed here, use trainer
from utils.distributed_utils import is_main_process # For prints
from utils.distributed_trainer import DistributedTrainer # Import trainer

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed


# Remove @power_meter.measure_power decorator
# Change function signature
# def train_efficientnet_distributed(rank, world_size, config): # Old signature
def run_efficientnet_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup EfficientNet training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode

    if is_main_process(rank):
         print(f"Rank {rank}: Running EfficientNet benchmark with precision {precision_mode}")

    # Prepare dataset
    img_size = config.get('img_size', 224) # Use img_size from config
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(img_size, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), # CIFAR-10 mean/std
    ])

    # Dataset name from config (defaults to CIFAR10 if not set)
    dataset_name = config.get('dataset', 'cifar10')
    if dataset_name == 'cifar10':
         train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    # elif dataset_name == 'imagenette': # Example of adding another dataset
    #     train_dataset = datasets.ImageNet(root='./data', split='train', download=True, transform=transform)
    #     # Needs subset of classes for imagenette potentially?
    else:
         raise ValueError(f"Unsupported dataset for EfficientNet: {dataset_name}")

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
        seed=config.get('seed', 42) # Pass seed
    )

    # Model setup - use variant from config
    variant = config.get('efficientnet_variant', 'b0')
    # Using default weights=None means training from scratch or randomly initialized
    # Adjust if using pretrained weights ('IMAGENET1K_V1') and fine-tuning head
    weights_enum = None # Assume training from scratch

    if variant == 'b0':
        model = models.efficientnet_b0(weights=weights_enum)
    elif variant == 'b1':
        model = models.efficientnet_b1(weights=weights_enum)
    elif variant == 'b2':
        model = models.efficientnet_b2(weights=weights_enum)
    elif variant == 'b3':
        model = models.efficientnet_b3(weights=weights_enum)
    elif variant == 'b4':
        model = models.efficientnet_b4(weights=weights_enum)
    elif variant == 'b5':
        model = models.efficientnet_b5(weights=weights_enum)
    elif variant == 'b6':
        model = models.efficientnet_b6(weights=weights_enum)
    elif variant == 'b7':
        model = models.efficientnet_b7(weights=weights_enum)
    else:
        if is_main_process(rank): print(f"Warning: Unknown EfficientNet variant '{variant}', using 'b0'")
        model = models.efficientnet_b0(weights=weights_enum)

    # Modify classifier for the number of dataset classes
    num_classes = config.get('num_classes', 10) # Default 10 for CIFAR10
    # EfficientNet's classifier is a Sequential module with Linear as the last layer
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)

    # Convert to distributed model
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()

    # Optimizer based on config
    optimizer_type = config.get('optimizer', 'AdamW')
    lr = config.get('lr', 0.001)
    weight_decay = config.get('weight_decay', 1e-5)

    if optimizer_type == 'AdamW':
         optimizer = optim.AdamW(
             model.parameters(),
             lr=lr,
             weight_decay=weight_decay,
             betas=config.get('betas', (0.9, 0.999)), # Add betas config if needed
             eps=config.get('adam_epsilon', 1e-8) # Add epsilon config
         )
    elif optimizer_type == 'SGD': # Although AdamW common for EfficientNet, support SGD
         optimizer = optim.SGD(
             model.parameters(),
             lr=lr,
             momentum=config.get('momentum', 0.9),
             weight_decay=weight_decay
         )
    else:
         raise ValueError(f"Unsupported optimizer type: {optimizer_type}")


    # Create learning rate scheduler
    scheduler = None
    max_epochs = config.get('max_epochs')
    sched_type = config.get('scheduler')

    if sched_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs # T_max is usually max_epochs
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
    elif sched_type == 'onecycle': # Needs steps_per_epoch
         total_steps = len(train_loader) * max_epochs // config.get('gradient_accumulation_steps', 1)
         scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.get('max_lr', lr * 10), # Max LR can be higher for OneCycle
            total_steps=total_steps # Needs total steps for OneCycle
            # or specify steps_per_epoch and epochs:
            # steps_per_epoch=len(train_loader) // config.get('gradient_accumulation_steps', 1),
            # epochs=max_epochs
         )
    elif sched_type == 'reduceonplateau': # Needs epoch metric
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config.get('scheduler_mode', 'min'), # min or max (for loss or accuracy)
            factor=config.get('scheduler_factor', 0.1),
            patience=config.get('scheduler_patience', 10),
            verbose=True
        )
        # Note: ReduceLROnPlateau requires a validation metric (or approximation from train loss)
        # Passed epoch average loss to trainer.train, which handles this

    elif sched_type is not None: # Catch unknown schedulers if a type is specified
         raise ValueError(f"Unsupported scheduler type: {sched_type}")

    # Run distributed training using the generic train method
    result_file = trainer.train(
        model=model,
        train_loader=train_loader,
        criterion=criterion, # Pass the loss function
        optimizer=optimizer,
        config=config,
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=False # It's classification
    )

    return result_file