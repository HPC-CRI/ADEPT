# models/distributed/gpt_neo.py
import os
import json
import time
import torch
import torch.distributed as dist # Keep import for trainer internal use
from torch.nn.parallel import DistributedDataParallel # Keep import
# from torch.utils.data import DataLoader, DistributedSampler # Redundant
from torch.optim import Adam, AdamW # Can use optim.AdamW or transformers.AdamW
from transformers import (
    GPTNeoForCausalLM,
    GPT2Tokenizer,
    get_linear_schedule_with_warmup,
    set_seed # Added
)
from datasets import load_dataset
# from utils.distributed_utils import is_main_process # Access via trainer
from utils.distributed_utils import is_main_process # Needed for some prints
from utils.distributed_trainer import DistributedTrainer # Import trainer
# from utils.data_utils import get_wikitext2 # May need this if get_wikitext2 is used

# from ea2p import PowerMeter # Removed
# power_meter = PowerMeter(project_name="AI_Traning") # Removed

# Remove @power_meter.measure_power decorator
# Change function signature
# def train_gpt_neo_distributed(rank, world_size, config): # Old signature
def run_gpt_neo_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup GPT-Neo training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    rank = trainer.rank
    world_size = trainer.world_size
    device = trainer.device
    precision_mode = trainer.precision_mode

    set_seed(config.get('seed', 42))

    if is_main_process(rank):
         print(f"Rank {rank}: Running GPT-Neo benchmark with precision {precision_mode}")

    # Load the tokenizer and base model
    model_name = config.get('model_name', 'EleutherAI/gpt-neo-125M')

    # Load model with appropriate dtype
    model_dtype = None
    if precision_mode == 'mixed_fp16':
        model_dtype = torch.float16
    elif precision_mode == 'mixed_bf16': # Trainer handles BF16 availability check
        model_dtype = torch.bfloat16

    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    # Set pad token to eos token for GPT models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    model = GPTNeoForCausalLM.from_pretrained(
        model_name,
        torch_dtype=model_dtype, # Pass dtype
    )
    # No move to device or DDP wrap yet. Model init often puts it on CPU first.

    # Load dataset
    dataset_name = config.get('dataset_name', 'wikitext') # Config uses dataset_name
    # Assuming wikitext logic similar to TinyLlama
    if dataset_name == 'wikitext':
        dataset = load_dataset('wikitext', 'wikitext-2-v1') # Using wikitext-2 as in original
        # Note: original config was wikitext2, TinyLlama config was wikitext. Consistency needed.
        # Assuming wikitext-2-v1 for GPT-Neo as in original code block.
        # Original code didn't use subsetting directly here, it tokenized a fraction first.
        # New approach: load full, subset, then tokenize/group.

        # Apply subsetting *before* tokenization/grouping for better control over sample count
        train_subset_size = config.get('train_subset_size') # This means number of original text samples
        if train_subset_size is not None:
             raw_train_dataset = dataset['train'].select(range(min(train_subset_size, len(dataset['train']))))
             if is_main_process(rank):
                 print(f"Using a subset of {len(raw_train_dataset)} raw samples from {dataset_name} train split.")
        else:
             raw_train_dataset = dataset['train']
             if is_main_process(rank):
                 print(f"Using full train split ({len(raw_train_dataset)} samples) from {dataset_name}.")

    else:
        raise ValueError(f"Unsupported dataset for GPT-Neo: {dataset_name}")


    # Data processing for language modeling with grouping
    block_size = config.get('max_length', 512)

    def tokenize_and_group(examples):
        # Tokenize all texts
        tokenized = tokenizer(examples["text"], truncation=False) # Do not truncate initially

        # Concatenate all tokenized texts
        concatenated = {k: sum(v, []) for k, v in tokenized.items()}
        total_length = len(concatenated["input_ids"])

        # Define block size chunks (non-overlapping, stride == block_size as in original GPT-Neo)
        stride = config.get('stride', block_size) # Allow configuring stride if needed
        if stride is None or stride <= 0: stride = block_size

        result = {
            "input_ids": [],
            "attention_mask": []
        }

        # Chunking
        for i in range(0, total_length - block_size + 1, stride):
             result["input_ids"].append(concatenated["input_ids"][i:i + block_size])
             result["attention_mask"].append(concatenated["attention_mask"][i:i + block_size])

        # Add labels for causal language modeling (labels = input_ids shifted)
        # HF CausalLMs handle label shifting internally if labels = input_ids
        result["labels"] = result["input_ids"].copy()

        return result

    num_proc = config.get('dataset_map_workers', 4)
    try:
         tokenized_datasets = raw_train_dataset.map( # Use the subsetted dataset
             tokenize_and_group,
             batched=True,
             batch_size=1000, # Process large batches of examples for efficiency
             num_proc=num_proc,
             remove_columns=raw_train_dataset.column_names, # Remove original columns
             desc="Tokenizing and grouping dataset"
         )
    except Exception as e:
         if is_main_process(rank):
              print(f"Warning: Dataset map with num_proc={num_proc} failed: {e}. Trying with num_proc=1.")
         tokenized_datasets = raw_train_dataset.map( # Use the subsetted dataset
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
        columns=["input_ids", "attention_mask", "labels"] # Ensure labels column exists
    )

    # Create distributed DataLoader
    batch_size = config.get('batch_size', 4) # Per-GPU batch size
    num_workers = config.get('num_workers', 2)
    # No collate_fn needed as map creates tensors of uniform size
    train_loader, sampler = trainer.prepare_dataloader(
        tokenized_datasets, # Use the processed dataset
        batch_size,
        num_workers=num_workers,
         seed=config.get('seed', 42)
    )

    # Convert model to distributed
    # is_causal_lm = True in config, trainer.prepare_model uses find_unused_parameters=False by default if model type implies it (like GPTs).
    model = trainer.prepare_model(model) # Moves to device, wraps in DDP


    # Prepare optimizer and scheduler
    # Use optimizer type from config, default AdamW common for LMs
    optimizer_type = config.get('optimizer', 'AdamW')
    lr = config.get('learning_rate', 5e-5)
    eps = config.get('adam_epsilon', 1e-8)
    weight_decay = config.get('weight_decay', 0.01)
    betas = config.get('betas', (0.9, 0.999)) # AdamW betas


    # HF AdamW excludes bias and layernorm weights from decay by default - torch AdamW does not.
    # Use torch.optim.AdamW here for explicit control, apply decay to all params.
    if optimizer_type == 'AdamW':
        # Option 1: Apply decay to all parameters
        optimizer = AdamW(
            model.parameters(),
            lr=lr,
            eps=eps,
            weight_decay=weight_decay,
            betas=betas
        )
        # Option 2: Exclude bias and LayerNorm from decay (common best practice for LMs)
        # param_optimizer = list(model.named_parameters())
        # no_decay = ['bias', 'LayerNorm.weight']
        # optimizer_grouped_parameters = [
        #     {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': weight_decay},
        #     {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
        # ]
        # optimizer = optim.AdamW(optimizer_grouped_parameters, lr=lr, eps=eps, betas=betas)
        # Let's stick to option 1 unless config specifies 'apply_decay_to_all=False'

    elif optimizer_type == 'Adam':
         optimizer = Adam(
             model.parameters(),
             lr=lr,
             eps=eps,
             weight_decay=weight_decay, # Adam has weight decay too
             betas=betas # Adam betas
         )
    else:
         raise ValueError(f"Unsupported optimizer type for GPT-Neo: {optimizer_type}")


    # Create scheduler
    scheduler = None # Default no scheduler unless specified

    max_epochs = config.get('max_epochs')
    gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
    # Need total steps for scheduler
    # Make sure length of train_loader accounts for drop_last=True if used
    total_steps = (len(train_loader) // gradient_accumulation_steps) * max_epochs
    warmup_ratio = config.get('warmup_ratio', 0.03) # Use common default
    warmup_steps = int(total_steps * warmup_ratio)

    sched_type = config.get('scheduler', 'linear') # Default to linear warmup + decay


    if sched_type == 'linear': # Linear warmup then linear decay (standard HF scheduler)
        # Assumes using get_linear_schedule_with_warmup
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
            max_lr=config.get('max_lr', lr), # OneCycle's max_lr
            total_steps=total_steps, # OneCycle needs total steps
         )
    elif sched_type is not None and sched_type != 'none':
         raise ValueError(f"Unsupported scheduler type: {sched_type}")

    # Loss function - GPTNeoForCausalLM returns outputs.loss
    criterion = None

    # Run distributed training using the generic train method
    result_file = trainer.train(
        model=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None
        optimizer=optimizer,
        config=config, # Pass full config
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=True # Signal to trainer to expect outputs.loss
        # Grad norm handled by trainer using config['max_grad_norm']
        # Accumulation steps handled by trainer using config['gradient_accumulation_steps']
    )

    # The generate_text_with_gpt_neo function was part of the original file
    # It's separate from training. Keep it if it's useful, but it's not used by the benchmark script itself.
    # It should probably be moved to a separate utility or inference script if needed elsewhere.
    # Keeping it here for completeness based on original file, but note it's outside the main benchmark flow.
    # Add device argument to generate_text for consistency?
    # def generate_text_with_gpt_neo(prompt, max_length=100, model_path=None, device=None): # Modified signature
    #    ... implementation ...
    # This function isn't called by the benchmark so doesn't need refactoring for DDP, only maybe device handling.
    # I'll comment it out or remove as it's not part of the requested *training* benchmark refactoring.


    return result_file