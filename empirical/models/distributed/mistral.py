# models/distributed/mistral.py
import os
import json
import time
import torch
import torch.distributed as dist # Keep import for trainer internal use
from torch.nn.parallel import DistributedDataParallel # Keep import
# from torch.utils.data import DataLoader, DistributedSampler # Redundant
from torch.optim import Adam, AdamW # Can use optim.AdamW or transformers.AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup, # Likely still using linear warmup/decay
    set_seed # Added
)
from datasets import load_dataset
# from utils.distributed_utils import is_main_process # Access via trainer
from utils.distributed_utils import is_main_process, is_bf16_available # Needed for prints/checks
from utils.distributed_trainer import DistributedTrainer # Import trainer
# from utils.data_utils import get_wikitext2 # If needed

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed


# Remove @power_meter.measure_power decorator
# Change function signature
# def train_mistral_distributed(rank, world_size, config): # Old signature
def run_mistral_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup Mistral training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode # Use trainer's precision mode

    set_seed(config.get('seed', 42))

    if is_main_process(rank):
         print(f"Rank {rank}: Running Mistral benchmark with precision {precision_mode}")
         if precision_mode != 'mixed_bf16':
             print(f"Warning: Training Mistral-7B usually requires mixed_bf16 or flash_attention/optimizations.")


    # Load the tokenizer and base model
    model_name = config.get('model_name', "mistralai/Mistral-7B-v0.1")

    # Mistral is large, needs BF16 or other memory savings on A100s
    # Load model with appropriate dtype (BF16 highly recommended for A100)
    # Even if precision_mode is FP16, for LLMs BF16 load+autocast BF16 is better on A100
    model_dtype = torch.bfloat16 if is_bf16_available() else (torch.float16 if precision_mode == 'mixed_fp16' else torch.float32)

    # Add gradient_checkpointing and potentially other memory saving arguments
    use_gradient_checkpointing = config.get('gradient_checkpointing', False) # Essential for large models
    # Use trust_remote_code=True for some models or if config indicates custom code
    trust_remote_code = config.get('trust_remote_code', False)

    # Mistral might benefit from Flash Attention if available (PyTorch >= 2.0)
    # Not controlling via config for this iteration, assumes transformers integrates it or default behavior

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with specific options for memory efficiency
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype, # Load weights in BF16/FP16 if possible
        # device_map='auto', # Use auto mapping could offload layers
        # The Trainer handles moving to device. Initial load with device_map seems conflicting with DDP prep.
        # Let's try loading with dtype only, trainer handles move and DDP.
        gradient_checkpointing=use_gradient_checkpointing, # Enable gradient checkpointing
        use_cache=False if use_gradient_checkpointing else True, # Disable use_cache when checkpointing
        trust_remote_code=trust_remote_code # Needed for some repos
    )
    # No move to device or DDP wrap yet

    # Load dataset - use very small subset
    dataset_name = config.get('dataset_name', 'wikitext') # Use wikitext as a light text dataset

    if dataset_name == 'wikitext':
         dataset = load_dataset('wikitext', 'wikitext-103-v1') # Standard LM dataset
         # Subset by number of documents/sections
         train_subset_size = config.get('train_subset_size', 10000) # Very small subset size for 7B model
         raw_train_dataset = dataset['train'].select(range(min(train_subset_size, len(dataset['train']))))
         if is_main_process(rank):
             print(f"Using a subset of {len(raw_train_dataset)} raw samples from wikitext-103 train split.")

    else:
        raise ValueError(f"Unsupported dataset for Mistral: {dataset_name}")


    # Data processing for language modeling with grouping
    block_size = config.get('max_length', 128) # Keep sequence length shorter for memory


    def tokenize_and_group(examples):
        # Tokenize all texts
        tokenized = tokenizer(examples["text"], truncation=False)

        # Concatenate all tokenized texts
        concatenated = {k: sum(v, []) for k, v in tokenized.items()}
        total_length = len(concatenated["input_ids"])

        # Define block size chunks (stride should be <= block_size)
        stride = config.get('stride', block_size) # Default to no overlap, adjust if needed

        result = {
            "input_ids": [],
            "attention_mask": []
        }

        for i in range(0, total_length - block_size + 1, stride):
             result["input_ids"].append(concatenated["input_ids"][i:i + block_size])
             result["attention_mask"].append(concatenated["attention_mask"][i:i + block_size])

        # Labels = input_ids for causal LM
        result["labels"] = result["input_ids"].copy()

        return result

    num_proc_map = config.get('dataset_map_workers', 4)
    if is_main_process(rank):
         print(f"Processing dataset with {len(raw_train_dataset)} raw samples...")

    try:
        tokenized_datasets = raw_train_dataset.map(
            tokenize_and_group,
            batched=True,
            batch_size=1000, # Batch size for map processing
            num_proc=num_proc_map,
            remove_columns=raw_train_dataset.column_names,
            desc="Tokenizing and grouping dataset"
        )
    except Exception as e:
         if is_main_process(rank):
              print(f"Warning: Dataset map with num_proc={num_proc_map} failed: {e}. Trying with num_proc=1.")
         tokenized_datasets = raw_train_dataset.map(
             tokenize_and_group,
             batched=True,
             batch_size=1000,
             num_proc=1,
             remove_columns=raw_train_dataset.column_names,
             desc="Tokenizing and grouping dataset (num_proc=1 fallback)"
         )

    if is_main_process(rank):
         print(f"Created {len(tokenized_datasets)} training blocks of size {block_size}.")


    # Set format for PyTorch
    tokenized_datasets.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    # Create distributed DataLoader
    batch_size = config.get('batch_size', 1) # Very small batch size per GPU
    num_workers = config.get('num_workers', 1) # Keep data loading simple
    # No collate_fn needed
    train_loader, sampler = trainer.prepare_dataloader(
        tokenized_datasets,
        batch_size,
        num_workers=num_workers,
        pin_memory=config.get('pin_memory', True),
        seed=config.get('seed', 42)
    )

    # Convert model to distributed
    # prepare_model sets find_unused_parameters=False for causal LMs
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP


    # Prepare optimizer
    optimizer_type = config.get('optimizer', 'AdamW')
    lr = config.get('learning_rate', 1e-5) # Lower LR for large models
    eps = config.get('adam_epsilon', 1e-8)
    weight_decay = config.get('weight_decay', 0.1)
    betas = config.get('betas', (0.9, 0.95)) # Common for LMs


    if optimizer_type == 'AdamW':
         optimizer = AdamW(
            model.parameters(),
            lr=lr,
            eps=eps,
            weight_decay=weight_decay,
            betas=betas
         )
    elif optimizer_type == 'Adam':
         optimizer = Adam(
             model.parameters(),
             lr=lr,
             eps=eps,
             weight_decay=weight_decay,
             betas=betas
         )
    else:
         raise ValueError(f"Unsupported optimizer type for Mistral: {optimizer_type}")

    # Create scheduler
    scheduler = None # Default no scheduler unless specified

    max_epochs = config.get('max_epochs', 1) # Expect very few epochs for benchmark
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 32) # High accumulation
    # total steps needs to be integer division
    total_steps = (len(train_loader) // gradient_accumulation_steps) * max_epochs
    warmup_ratio = config.get('warmup_ratio', 0.03)
    warmup_steps = int(total_steps * warmup_ratio)

    sched_type = config.get('scheduler', 'linear') # Default to linear


    if sched_type == 'linear':
         from transformers import get_linear_schedule_with_warmup
         scheduler = get_linear_schedule_with_warmup(
             optimizer,
             num_warmup_steps=warmup_steps,
             num_training_steps=total_steps
         )
    elif sched_type == 'cosine':
         from transformers import get_cosine_schedule_with_warmup
         scheduler = get_cosine_schedule_with_warmup(
             optimizer,
             num_warmup_steps=warmup_steps,
             num_training_steps=total_steps
         )
    elif sched_type == 'onecycle':
         scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.get('max_lr', lr),
            total_steps=total_steps,
         )
    elif sched_type is not None and sched_type != 'none':
         raise ValueError(f"Unsupported scheduler type: {sched_type}")


    # Loss function - Mistral returns outputs.loss
    criterion = None

    # Run distributed training using the generic train method
    # config is passed for GAS, logging_steps, max_grad_norm, etc.
    result_file = trainer.train(
        model=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None
        optimizer=optimizer,
        config=config, # Pass full config
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=True # Indicate that the model provides .loss
        # Gradient checkpointing and accumulation steps are handled by the trainer based on config
    )

    return result_file