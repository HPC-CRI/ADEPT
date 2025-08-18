# models/distributed/tinyllama.py
import os
import json
import time
import torch
import torch.distributed as dist # Keep import for trainer internal use
from torch.nn.parallel import DistributedDataParallel # Keep import
import torch.optim as optim # Keep import for optimizer
from torch.optim import AdamW # Can use optim.AdamW or transformers.AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed # Added
)
from datasets import load_dataset
# from accelerate import Accelerator # Seems unused now? Removed if so.
# from utils.distributed_utils import is_main_process # Access via trainer
from utils.distributed_utils import is_main_process, is_bf16_available # Needed for prints/checks
from utils.distributed_trainer import DistributedTrainer # Import trainer

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed

# Remove @power_meter.measure_power decorator
# Change function signature
# def train_tinyllama_distributed(rank, world_size, config): # Old signature
def run_tinyllama_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup TinyLlama training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode # Use trainer's precision mode

    # Set seed for reproducibility
    set_seed(config.get('seed', 42))

    if is_main_process(rank):
         print(f"Rank {rank}: Running TinyLlama benchmark with precision {precision_mode}")
         if precision_mode == 'mixed_bf16' and not is_bf16_available():
              print(f"Warning: BF16 requested but not supported. Trainer fallback should handle this.")

    # Load the tokenizer and base model
    model_name = config.get('model_name', "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")

    # Load model with appropriate dtype for mixed precision if needed
    model_dtype = None # Default is usually float32
    if precision_mode == 'mixed_fp16':
        model_dtype = torch.float16
    elif precision_mode == 'mixed_bf16':
         # HF models can often load weights directly in BF16/FP16
        model_dtype = torch.bfloat16
    # Pass device_map='auto' or { "": rank } with from_pretrained to potentially offload or load directly onto device
    # Loading directly onto device with dtype is good for VRAM efficiency from the start
    # But prepare_model expects CPU initially? No, it expects nn.Module which it moves.
    # Load on meta device first maybe? Or load with dtype and let prepare_model handle move?
    # Let's load with dtype, HF takes care of initial tensor types. trainer.prepare_model moves.

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Set pad token to eos token for LLM models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    # Add gradient_checkpointing arg from config if needed (for VRAM saving)
    use_gradient_checkpointing = config.get('gradient_checkpointing', False)


    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype, # Pass dtype
        use_cache=False if config.get('gradient_checkpointing', False) else True
    )
    # No move to device or DDP wrap yet

    # Load dataset
    dataset_name = config.get('dataset_name', 'wikitext')

    # Original code used fraction for wikitext, max_samples for openwebtext.
    # New approach uses train_subset_size representing number of samples *before* grouping/chunking.
    # For wikitext-103, let train_subset_size mean number of original *documents* or sections.
    # The chunking will then create many smaller 'samples'.

    if dataset_name == 'openwebtext':
        # This is a streaming dataset. Convert to iterable/regular dataset then select.
        # `load_dataset` with streaming=True gives an IterableDataset. select isn't standard.
        # Load without streaming, then select or iterate/sample.
        if is_main_process(rank):
            print(f"Loading openwebtext without streaming (may take time)...")
        dataset = load_dataset('Skylion007/openwebtext', streaming=False, trust_remote_code=True)
        # The size of openwebtext full is large. Limit explicitly by config['train_subset_size'] samples.
        train_subset_size = config.get('train_subset_size', 10000) # Default smaller for OpenWebText if full isn't intended
        raw_train_dataset = dataset['train'].select(range(min(train_subset_size, len(dataset['train']))))
        if is_main_process(rank):
              print(f"Using {len(raw_train_dataset)} raw samples from openwebtext train split.")

    elif dataset_name == 'wikitext':
        # Use wikitext-103 as it's more common for LLMs than wikitext-2
        dataset = load_dataset('wikitext', 'wikitext-103-v1')
        # Subset by number of documents
        train_subset_size = config.get('train_subset_size', len(dataset['train'])) # Default to full train if not specified
        raw_train_dataset = dataset['train'].select(range(min(train_subset_size, len(dataset['train']))))
        if is_main_process(rank):
            print(f"Using {len(raw_train_dataset)} raw samples from wikitext-103 train split.")

    else:
        raise ValueError(f"Unsupported dataset for TinyLlama: {dataset_name}")

    # Data processing for language modeling with grouping
    block_size = config.get('max_length', 512)

    def tokenize_and_group(examples):
        # Tokenize all texts
        tokenized = tokenizer(examples["text"], truncation=False)

        # Concatenate all tokenized texts
        concatenated = {k: sum(v, []) for k, v in tokenized.items()}
        total_length = len(concatenated["input_ids"])

        # Define block size chunks with overlap (or no overlap based on stride)
        stride = config.get('stride', block_size) # Default to no overlap
        if stride is None or stride <= 0 or stride > block_size: stride = block_size # Validate stride

        result = {
            "input_ids": [],
            "attention_mask": []
        }

        # Chunking
        # If using stride < block_size, this creates overlapping chunks
        # Labels should be masked for overlap tokens during training loss calculation.
        # However, HF causal LMs (like Llama) handle loss calc on input_ids/labels batch internally
        # when labels=input_ids. They shift the labels and only compute loss on positions > start token.
        # So simple chunking with stride is OK if labels = input_ids.
        for i in range(0, total_length - block_size + 1, stride):
             result["input_ids"].append(concatenated["input_ids"][i:i + block_size])
             result["attention_mask"].append(concatenated["attention_mask"][i:i + block_size])

        # Add labels for causal language modeling
        # HF Causal LMs compute loss based on inputs/labels pair.
        # Using input_ids as labels trains the model to predict the next token.
        result["labels"] = result["input_ids"].copy()

        return result

    num_proc_map = config.get('dataset_map_workers', 4) # Workers for dataset map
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
    batch_size = config.get('batch_size', 8) # Per-GPU batch size
    num_workers = config.get('num_workers', 2) # Data loader workers
    # No specific collate_fn needed
    train_loader, sampler = trainer.prepare_dataloader(
        tokenized_datasets, # Use the processed data
        batch_size,
        num_workers=num_workers,
        pin_memory=config.get('pin_memory', True),
        seed=config.get('seed', 42)
    )

    # Convert model to distributed
    # is_causal_lm = True in config, prepare_model will use find_unused_parameters=False
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP


    # Prepare optimizer
    optimizer_type = config.get('optimizer', 'AdamW')
    lr = config.get('learning_rate', 5e-5)
    eps = config.get('adam_epsilon', 1e-8)
    weight_decay = config.get('weight_decay', 0.01)
    betas = config.get('betas', (0.9, 0.95)) # Common betas for LMs

    if optimizer_type == 'AdamW':
         optimizer = AdamW( # Using transformers AdamW which excludes bias/LN decay by default
            model.parameters(),
            lr=lr,
            eps=eps,
            # transformers AdamW handles weight_decay application excluding bias/ln by default
            weight_decay=weight_decay # Pass weight decay
         )
         # Note: If using torch.optim.AdamW and wanting exclusion, need manual param grouping.
         # HF Trainer/transformers library default uses AdamW with bias/LN exclusion. Let's trust that.

    elif optimizer_type == 'Adam': # torch.optim.Adam
         optimizer = optim.Adam(
             model.parameters(),
             lr=lr,
             eps=eps,
             weight_decay=weight_decay, # torch Adam weight_decay applies to all params
             betas=betas # torch Adam betas
         )
    elif optimizer_type == 'SGD': # Not typical for LLMs
         optimizer = optim.SGD(
             model.parameters(),
             lr=lr,
             momentum=config.get('momentum', 0.9),
             weight_decay=weight_decay
         )
    else:
         raise ValueError(f"Unsupported optimizer type for TinyLlama: {optimizer_type}")

    # Create scheduler
    scheduler = None # Default no scheduler unless specified

    max_epochs = config.get('max_epochs')
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    # Need total steps for scheduler
    # Total steps calculation considers accumulation
    total_steps = (len(train_loader) // gradient_accumulation_steps) * max_epochs # Ensure integer division

    warmup_ratio = config.get('warmup_ratio', 0.03) # Use common default
    warmup_steps = int(total_steps * warmup_ratio)

    sched_type = config.get('scheduler', 'linear') # Default to linear for LMs

    if sched_type == 'linear': # Linear warmup + decay
        from transformers import get_linear_schedule_with_warmup
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    elif sched_type == 'cosine': # Cosine with warmup
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
    elif sched_type == 'constant': # Constant LR with warmup
         from transformers import get_constant_schedule_with_warmup
         scheduler = get_constant_schedule_with_warmup(
             optimizer,
             num_warmup_steps=warmup_steps
         )
    elif sched_type == 'onecycle': # OneCycle policy
         scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.get('max_lr', lr),
            total_steps=total_steps,
         )
    elif sched_type is not None and sched_type != 'none':
         raise ValueError(f"Unsupported scheduler type: {sched_type}")

    # Loss function - AutoModelForCausalLM (and Llama models) returns outputs.loss
    criterion = None

    # Run distributed training using the generic train method
    # trainer.train handles logging, gradient accumulation, precision, scheduler stepping, saving
    result_file = trainer.train(
        model_name=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None
        optimizer=optimizer,
        config=config, # Pass full config for gradient accumulation steps, logging etc.
        sampler=sampler, # Pass sampler for epoch setting
        scheduler=scheduler, # Pass scheduler
        is_causal_lm=True # Indicate that the model provides .loss
        # Grad norm handled by trainer using config['max_grad_norm']
    )

    # The model saving logic and final print are now handled inside trainer.train on rank 0

    # trainer.train returns the result file path on rank 0, or None otherwise
    return result_file # Propagate the result file path