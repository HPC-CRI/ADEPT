# models/distributed/distilbert.py
import os
import json
import time
import torch
import torch.distributed as dist # Keep import for trainer internal use
from torch.nn.parallel import DistributedDataParallel # Keep import
# from torch.utils.data import DataLoader, DistributedSampler # Redundant
from torch.optim import AdamW # Can use optim.AdamW or transformers.AdamW
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizer,
    get_linear_schedule_with_warmup,
    set_seed # Added for consistency
)
from datasets import load_dataset
# from utils.distributed_utils import is_main_process # Access via trainer
from utils.distributed_utils import is_main_process # Needed for some prints
from utils.distributed_trainer import DistributedTrainer # Import trainer

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed


# Remove @power_meter.measure_power decorator
# Change function signature
# def train_distilbert_distributed(rank, world_size, config): # Old signature
def run_distilbert_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup DistilBERT training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode

    set_seed(config.get('seed', 42))

    if is_main_process(rank):
         print(f"Rank {rank}: Running DistilBERT benchmark with precision {precision_mode}")

    # Load the tokenizer and base model
    model_name = 'distilbert-base-uncased' # Config can override?
    model_name = config.get('model_name', 'distilbert-base-uncased') # Use config for model_name

    # Load model with appropriate dtype
    model_dtype = None
    if precision_mode == 'mixed_fp16':
        model_dtype = torch.float16
    elif precision_mode == 'mixed_bf16': # Trainer handles BF16 availability check
        model_dtype = torch.bfloat16

    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
     # Ensure tokenizer has pad token
    if tokenizer.pad_token is None:
         tokenizer.pad_token = tokenizer.eos_token

    model = DistilBertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=config.get('num_labels', 2),
        torch_dtype=model_dtype, # Pass dtype
    )
    # No move to device or DDP wrap yet

    # Load dataset
    dataset_name = config.get('dataset', 'glue')
    dataset_config = config.get('dataset_config', 'sst2')
    dataset = load_dataset(dataset_name, dataset_config)

    # Apply subsetting
    train_subset_size = config.get('train_subset_size')
    if train_subset_size is not None:
         train_dataset = dataset['train'].select(range(min(train_subset_size, len(dataset['train']))))
         if is_main_process(rank):
              print(f"Using a subset of {len(train_dataset)} samples from {dataset_name}/{dataset_config} train split.")
    else:
         train_dataset = dataset['train']
         if is_main_process(rank):
              print(f"Using full train split ({len(train_dataset)} samples) from {dataset_name}/{dataset_config}.")

    # Tokenize the dataset
    def tokenize_function(examples):
         # Determine text column(s) - use generic logic if possible
        text_column_names = [name for name in train_dataset.column_names if name in ["sentence", "text", "text_a", "text_b"]]
        if not text_column_names:
             raise ValueError("Could not find suitable text column in dataset.")

        if len(text_column_names) == 1: # Simple case
             text_col = text_column_names[0]
             return tokenizer(
                 examples[text_col],
                 padding='max_length',
                 truncation=True,
                 max_length=config.get('max_length', 128)
             )
        elif len(text_column_names) == 2 and "text_a" in text_column_names and "text_b" in text_column_names: # Pair case
             return tokenizer(
                 examples["text_a"],
                 examples["text_b"],
                 padding='max_length',
                 truncation=True,
                 max_length=config.get('max_length', 128)
             )
        else:
              # Default to handling common DistilBERT input if complex pair logic isn't needed
              return tokenizer(
                  examples['sentence' if 'sentence' in examples else 'text'], # Assume one of these
                  padding='max_length',
                  truncation=True,
                  max_length=config.get('max_length', 128)
              )


    num_proc = config.get('dataset_map_workers', 4)
    try:
         train_dataset = train_dataset.map(
             tokenize_function,
             batched=True,
             desc="Running tokenizer on dataset",
             num_proc=num_proc,
             remove_columns=[name for name in train_dataset.column_names if name not in ["input_ids", "attention_mask", "token_type_ids", "label", "labels"]]
         )
    except Exception as e:
         if is_main_process(rank):
              print(f"Warning: Dataset map with num_proc={num_proc} failed: {e}. Trying with num_proc=1.")
         train_dataset = train_dataset.map(
             tokenize_function,
             batched=True,
             desc="Running tokenizer on dataset (num_proc=1 fallback)",
             num_proc=1,
             remove_columns=[name for name in train_dataset.column_names if name not in ["input_ids", "attention_mask", "token_type_ids", "label", "labels"]]
         )

    # Set format for PyTorch
    # DistilBERT does NOT use token_type_ids typically.
    train_dataset.set_format(
        type='torch',
        columns=['input_ids', 'attention_mask', 'label']
    )
    # Rename label if exists
    if 'label' in train_dataset.column_names:
        train_dataset = train_dataset.rename_column('label', 'labels')


    # Create distributed DataLoader
    batch_size = config.get('batch_size', 32) # Per-GPU
    num_workers = config.get('num_workers', 4)
    train_loader, sampler = trainer.prepare_dataloader(
        train_dataset,
        batch_size,
        num_workers=num_workers,
         seed=config.get('seed', 42)
    )

    # Convert model to distributed
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP

    # Prepare optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 5e-5),
        eps=config.get('adam_epsilon', 1e-8),
        weight_decay=config.get('weight_decay', 0.0) # Add weight decay
    )

    max_epochs = config.get('max_epochs', 3)
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    total_steps = (len(train_loader) // gradient_accumulation_steps) * max_epochs
    warmup_ratio = config.get('warmup_ratio', 0.03) # Use common config default if not specified
    warmup_steps = int(total_steps * warmup_ratio)


    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Loss function - DistilBertForSequenceClassification returns outputs.loss
    criterion = None

    # Run distributed training using the generic train method
    result_file = trainer.train(
        model_name=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None
        optimizer=optimizer,
        config=config,
        sampler=sampler,
        scheduler=scheduler,
        # No specific flag needed for loss check
    )

    return result_file