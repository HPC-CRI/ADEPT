# models/distributed/albert.py
import os
import json
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel # Keep import for trainer internal use
# from torch.utils.data import DataLoader, DistributedSampler # Redundant, trainer has this
from torch.optim import AdamW
from transformers import (
    AlbertForSequenceClassification,
    AlbertTokenizer,
    get_linear_schedule_with_warmup,
    set_seed # Added for consistency
)
from datasets import load_dataset
# from utils.distributed_utils import is_main_process # Redundant, access via trainer
from utils.distributed_utils import is_main_process # Needed for some prints
from utils.distributed_trainer import DistributedTrainer # Import trainer

# from ea2p import PowerMeter # Removed PowerMeter decorator and init
# power_meter = PowerMeter(project_name="AI_Traning") # Removed


# Remove @power_meter.measure_power decorator
# Change function signature
# def train_albert_distributed(rank, world_size, config): # Old signature
def run_albert_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup ALBERT training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    # Do NOT initialize DDP, set device, or cleanup here.
    # The trainer is already initialized with these.
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode

    # Set seed for reproducibility within the process
    set_seed(config.get('seed', 42))

    if is_main_process(rank):
         print(f"Rank {rank}: Running ALBERT benchmark with precision {precision_mode}")

    # Load the tokenizer and base model
    model_name = config.get('albert_version', 'albert-base-v2')

    # Load model with appropriate dtype for mixed precision if needed
    model_dtype = None
    if precision_mode == 'mixed_fp16':
        model_dtype = torch.float16
    elif precision_mode == 'mixed_bf16': # Trainer handles BF16 availability check internally
        model_dtype = torch.bfloat16

    tokenizer = AlbertTokenizer.from_pretrained(model_name)
    # Ensure tokenizer has pad token, necessary for some HF tasks/datasets
    if tokenizer.pad_token is None:
         tokenizer.pad_token = tokenizer.eos_token # Use EOS if pad token is None

    model = AlbertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=config.get('num_labels', 2),
        torch_dtype=model_dtype, # Pass dtype here
    )
    # Do NOT move model to device or wrap with DDP yet. trainer.prepare_model handles this.

    # Load dataset (using a small dataset for benchmarking)
    dataset_name = config.get('dataset', 'glue')
    dataset_config = config.get('dataset_config', 'sst2')

    # Load the full dataset split first
    dataset = load_dataset(dataset_name, dataset_config)

    # Apply subsetting based on config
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
        # Determine which text field to use based on the dataset config
        # Use the columns info from the loaded dataset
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
        elif len(text_column_names) == 2 and "text_a" in text_column_names and "text_b" in text_column_names: # Pair case (e.g. MNLI)
             return tokenizer(
                examples["text_a"],
                examples["text_b"],
                padding='max_length',
                truncation=True,
                max_length=config.get('max_length', 128)
             )
        else:
             raise ValueError(f"Unexpected text columns format: {text_column_names}")

    # Use num_proc for faster mapping
    num_proc = config.get('dataset_map_workers', 4)
    try:
        train_dataset = train_dataset.map(
            tokenize_function,
            batched=True,
            desc="Running tokenizer on dataset",
            num_proc=num_proc,
            # Remove original text columns after tokenization
            remove_columns=[name for name in train_dataset.column_names if name not in ["input_ids", "attention_mask", "token_type_ids", "label", "labels"]] # Adjust if other columns needed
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
    # Columns should include those expected by the model's forward method (**batch_dict)
    columns = ['input_ids', 'attention_mask', 'label']
    if 'token_type_ids' in train_dataset.features:
        columns.append('token_type_ids')

    train_dataset.set_format(type='torch', columns=columns)
    # Rename the label column to 'labels' as expected by HF SequenceClassification models
    # Do this only if 'label' column exists
    if 'label' in train_dataset.column_names:
        train_dataset = train_dataset.rename_column('label', 'labels')
    # else: raise ValueError("Dataset does not contain a 'label' column.") # Maybe don't raise, dataset might not have labels during benchmark

    # Create distributed DataLoader using the trainer's utility
    # batch_size in config is per-GPU batch size
    batch_size = config.get('batch_size', 16)
    num_workers = config.get('num_workers', 4)
    # No specific data collator needed as map handles padding/truncation, set_format gives tensors
    # However, HF often recommends DataCollators - maybe review this for performance
    # DataCollatorWithPadding is a common choice if padding wasn't fixed in map
    # For fixed padding as done here, standard DataLoader is fine with tensors
    train_loader, sampler = trainer.prepare_dataloader(
        train_dataset,
        batch_size,
        num_workers=num_workers,
        seed=config.get('seed', 42) # Pass seed
    )

    # Convert model to distributed using the trainer's utility
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP

    # Prepare optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 3e-5),
        eps=config.get('adam_epsilon', 1e-8),
        weight_decay=config.get('weight_decay', 0.0) # Add weight decay from config
    )

    # Calculate training steps based on dataloader size and epochs (consider gradient accumulation)
    max_epochs = config.get('max_epochs', 3)
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    total_steps = (len(train_loader) // gradient_accumulation_steps) * max_epochs # Effective total steps
    warmup_steps = int(total_steps * config.get('warmup_ratio', 0.03))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    # Loss function - ALBERTForSequenceClassification returns loss directly via outputs.loss
    # Criterion can be None if model handles loss internally
    criterion = None # Model provides .loss

    # Run distributed training using the generic train method
    result_file = trainer.train(
        model_name=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None
        optimizer=optimizer,
        config=config,
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=False # It's classification, but model outputs have loss. Trainer needs to check outputs.loss.
                           # Reverted logic in Trainer to just check for outputs.loss if criterion is None.
                           # No specific flag needed now.
    )

    # trainer.train handles saving results on rank 0 and returning the path
    return result_file