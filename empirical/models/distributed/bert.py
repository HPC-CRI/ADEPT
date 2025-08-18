# models/distributed/bert.py
import torch
import torch.nn as nn
import torch.optim as optim
from transformers import BertForMaskedLM, BertTokenizer, DataCollatorForLanguageModeling
# DataCollator doesn't need DistributedSampler, it works with any dataset subset
# from torch.utils.data import DataLoader # Redundant, Trainer has dataloader prep
from utils.distributed_trainer import DistributedTrainer # Import the Trainer
from utils.distributed_utils import is_main_process, is_bf16_available

from ea2p import PowerMeter # Our package - decorator is now on the entry point in train_distributed.py
# power_meter = PowerMeter(project_name="AI_Traning") # Remove Initialization here


# Remove the @power_meter decorator from this function. It's on distributed_benchmark_entry.
# Add a standard entry function name that accepts the trainer instance.
# def train_bert_distributed(rank, world_size, config): # OLD signature
def run_bert_benchmark(trainer: DistributedTrainer, config: dict):
    """
    Setup BERT training benchmark using the DistributedTrainer.
    Called by the distributed benchmark entry function.
    """
    # Do NOT initialize DDP, set device, or cleanup here.
    # The trainer is already initialized with these.
    # rank = trainer.rank # Get rank/world_size from trainer
    # world_size = trainer.world_size
    # device = trainer.device
    # precision_mode = trainer.precision_mode

    # Get pretrained model based on size
    model_size = config.get('model_size', 'mini')
    if model_size == 'mini':
        bert_model_name = "prajjwal1/bert-mini"
    elif model_size == 'small':
        bert_model_name = "prajjwal1/bert-small"
    elif model_size == 'medium':
        bert_model_name = "prajjwal1/bert-medium"
    elif model_size == 'tiny':
         bert_model_name = "google/bert_uncased_L-4_H-256_A-4"
    else:
         # Allow full base model too?
         bert_model_name = config.get('model_name', "bert-base-uncased") # Add ability to specify base HF name

    # Load tokenizer and model
    # Use the appropriate dtype when loading the model weights if possible
    # HF from_pretrained allows this
    model_dtype = None
    if config.get('precision_mode') == 'mixed_fp16':
        model_dtype = torch.float16
    elif config.get('precision_mode') == 'mixed_bf16' and is_bf16_available():
        model_dtype = torch.bfloat16
    # If not mixed, defaults to FP32 when loading from FP32 weights

    tokenizer = BertTokenizer.from_pretrained(bert_model_name)

    # Load model weights using appropriate dtype if specified
    model = BertForMaskedLM.from_pretrained(bert_model_name, torch_dtype=model_dtype)

    # Get dataset (assuming get_wikitext2 exists and returns HF DatasetDict)
    from utils.data_utils import get_wikitext2
    raw_dataset = get_wikitext2(config['batch_size'], config['sequence_length'])

    # Tokenize dataset
    def tokenize_function(examples):
        # The return_special_tokens_mask is needed for DataCollatorForLanguageModeling
        return tokenizer(examples["text"], truncation=True, max_length=config['sequence_length'],
                         padding="max_length", return_special_tokens_mask=True)

    # Use num_proc for faster mapping if sufficient cores
    num_proc = config.get('dataset_map_workers', 4) # Configurable worker count for dataset map
    try:
        tokenized_dataset = raw_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"],
            num_proc=num_proc
        )
    except Exception as e:
         if is_main_process(trainer.rank):
             print(f"Error during dataset mapping: {e}")
             print("Attempting mapping without multiprocessing (num_proc=1)")
         tokenized_dataset = raw_dataset.map(
             tokenize_function,
             batched=True,
             remove_columns=["text"],
             num_proc=1
         )


    # Keep only a small subset for quick benchmarking
    train_size = config.get('train_subset_size', 5000) # Configurable subset size
    tokenized_dataset["train"] = tokenized_dataset["train"].select(range(min(train_size, len(tokenized_dataset["train"]))))
    if is_main_process(trainer.rank):
         print(f"Using a subset of {len(tokenized_dataset['train'])} samples for training.")


    # Create data collator for masked language modeling
    # The collator handles masking and formatting tensors for the model
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm_probability=config.get('mlm_probability', 0.15)
    )

    # Create distributed DataLoader using the trainer's utility
    batch_size = config.get('batch_size') # Per-GPU batch size from config
    num_workers = config.get('num_workers', 4)
    # Dataloader needs the collate_fn
    train_loader, sampler = trainer.prepare_dataloader(
        tokenized_dataset["train"],
        batch_size,
        num_workers=num_workers,
        collate_fn=data_collator, # Pass the collator
        # Pass seed from config to prepare_dataloader for sampler seed
        seed=config.get('seed', 42)
    )

    # Convert model to distributed using the trainer's utility
    # trainer.prepare_model moves model to device and wraps in DDP
    model = trainer.prepare_model(model)


    # Optimizer
    # Parameters might benefit from exclusion of bias and LayerNorm weights for decay
    # Default AdamW in HuggingFace often handles this. Using standard AdamW here.
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.get('learning_rate', 5e-5),
        eps=config.get('adam_epsilon', 1e-8)
        # Add weight_decay from config if needed
    )

    # Scheduler - Need max_epochs and total_steps (len(train_loader) * max_epochs / gas)
    # Assuming get_linear_schedule_with_warmup is needed. Calculate steps.
    # The Trainer handles scheduler stepping (either batch-wise for OneCycleLR or epoch-wise for others).
    max_epochs = config.get('max_epochs')
    # Adjust total steps for gradient accumulation
    total_steps = (len(train_loader) // config.get('gradient_accumulation_steps', 1)) * max_epochs
    warmup_steps = int(total_steps * config.get('warmup_ratio', 0.03))

    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(
         optimizer,
         num_warmup_steps=warmup_steps,
         num_training_steps=total_steps
    )


    # Loss function - BertForMaskedLM outputs loss directly, so criterion is None
    # The trainer's `is_causal_lm` flag (or similar mechanism) should handle this.
    # BERT MLMâs output is loss if labels are provided in the batch dict.
    # The generic train method in Trainer should look for outputs.loss if criterion is None.
    criterion = None # BertForMaskedLM computes its own loss

    # Run distributed training using the *generic* train method from the trainer
    # Need to tell the trainer how to handle this batch/model (e.g., its loss is .loss)
    result_file = trainer.train(
        model=model,
        train_loader=train_loader,
        criterion=criterion, # Pass None, as model calculates loss
        optimizer=optimizer,
        config=config, # Pass the full config
        sampler=sampler,
        scheduler=scheduler,
        is_causal_lm=True
    )

    # result_file is the path on rank 0 or None on other ranks
    return result_file # trainer.train handles saving and returning the path
