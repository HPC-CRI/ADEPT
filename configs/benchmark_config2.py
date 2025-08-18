COMMON_CONFIG = {
    'max_epochs': 5, # Adjusted lower overall, specific models might need more
    # 'device': 'cuda', # Handled by trainer
    'num_gpus': 4,     # Default world_size, can be overridden by --world-size arg
    'precision_mode': 'fp32', # Default: 'fp32', 'tf32', 'mixed_fp16', 'mixed_bf16'
    'log_interval': 5, # Log more frequently for benchmark insight
    'save_checkpoints': False,
    'warmup_ratio': 0.05, # Increased slightly
    'num_workers': 4, # Dataset workers
    'seed': 42, # Random seed
    'gradient_accumulation_steps': 1, # Default: no accumulation
    'max_grad_norm': 1.0, # Default gradient clipping
    'output_dir': './results', # Where to save JSON results and plots
    'train_subset_size': None, # Use full dataset unless specified per model or globally
    # For vision models, might add image size etc.
    'img_size': 224, # Common image size for many vision models
}

MODEL_CONFIGS = {
    'vgg16': {
        'dataset': 'cifar10',
        # img_size from COMMON_CONFIG
        'batch_size': 256, # Larger batch size on A100s
        'train_subset_size': 50000, # Use 20k samples for faster runs (~400 batches @ bs=128)
        'max_epochs': 30, # Calibrate epochs/subset_size for 1 hour
        'scheduler': 'step',
        'lr': 0.01,
        'weight_decay': 5e-4,
        'num_workers': 4, # Adjust based on CPU availability vs GPU work
    },
    'resnet50': {
        'dataset': 'cifar10',
        # img_size from COMMON_CONFIG
        'batch_size': 256,
        'train_subset_size': 50000, # Same subset size as VGG for comparability
        'max_epochs': 30, # Calibrate
        'scheduler': 'cosine',
        'lr': 0.1,
        'warmup_epochs': 2, # Shorter warmup
        'weight_decay': 1e-4,
        'num_workers': 4,
    },
    'vit': {
        'vit_variant': 'b_16',
        'dataset': 'cifar10',
        # img_size from COMMON_CONFIG
        'batch_size': 256, # ViT batch size usually smaller due to self-attention
        'train_subset_size': 50000, # Smaller subset for ViT
        'max_epochs': 30, # Calibrate
        'lr': 0.0005,
        'weight_decay': 0.05,
        # betas defaults to AdamW standard in Trainer
        'use_scheduler': True, # Let trainer add cosine scheduler by default
        'num_workers': 4,
    },
    'distilbert': {
        'model_name': 'distilbert-base-uncased',
        'dataset': 'glue',
        'dataset_config': 'sst2',
        'train_subset_size': 67349, # Use 10k samples (orig train is ~67k)
        'batch_size': 128, # Increase batch size per GPU
        'max_length': 256,
        'num_labels': 2,
        'max_epochs': 10,
        'learning_rate': 5e-5,
        'adam_epsilon': 1e-8,
        'num_workers': 4, # Good for text processing
    },
    'albert': {
        'albert_version': 'albert-base-v2',
        'dataset': 'glue',
        'dataset_config': 'sst2',
        'train_subset_size': 67349, # Same subset as DistilBERT
        'batch_size': 128, # Can vary slightly
        'max_length': 256,
        'num_labels': 2,
        'max_epochs': 10,
        'learning_rate': 3e-5,
        'adam_epsilon': 1e-8,
        'num_workers': 4,
    },
    'tinyllama': {
        # This requires BF16 or FP16 mixing on A100s for efficiency
        'precision_mode': 'mixed_bf16', # Explicitly request BF16 if supported
        'model_name': 'TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T',
        'dataset_name': 'wikitext', # Using wikitext-103-v1
        'dataset_fraction': None, # Use dataset_fraction instead of subset_size for Wikitext Language Models
        'train_subset_size': 5000000, # Target ~5M tokens in the subset before chunking - adjust for ~1hr runtime (wikitext-103 has ~100M tokens)
                                     # Note: data processing groups tokens, actual 'samples' = chunks
        'batch_size': 16,       # Per-GPU batch size - should be manageable
        'max_length': 512, # Context window
        'is_causal_lm': True, # Flag for trainer
        'gradient_checkpointing': False, # Test without first if memory allows
        'gradient_accumulation_steps': 8, # Accumulate gradients over 8 steps
        'max_epochs': 5, # Fewer epochs due to larger dataset/model
        'learning_rate': 5e-5,
        'weight_decay': 0.01,
        'betas': (0.9, 0.95),
        'max_grad_norm': 1.0,
        'num_workers': 4, # Less workers for large text dataset processing during map
        'dataset_map_workers': 8, # More workers for tokenization step
        'logging_steps': 10, # Log every 10 optimizer steps (every 80 dataloader batches)
        # 'stride': 512 # Default to block_size if not set (no overlap) - maybe adjust? default=0.75 * block_size often good. Let's stick to 512 stride for wikitext unless dataset map function supports stride parameter.
        # The current tokenize_and_group uses block_size as stride. Need to update TinyLlama data proc or config for stride.
    },
    'bert': { # Assuming MLM, small model
        'model_size': 'mini', # Use the mini version
        'dataset': 'wikitext', # Changed to use standard wikitext data like TinyLlama, then tokenized
        'train_subset_size': 500000, # Subset size for MLM training (~500k tokens)
        'batch_size': 64, # Increased batch size
        'sequence_length': 128,
        'max_epochs': 5, # Adjusted
        'learning_rate': 5e-5,
        'adam_epsilon': 1e-8,
        'mlm_probability': 0.15,
        'num_workers': 4,
        'dataset_map_workers': 4,
    },
    'electra': { # Assuming small discriminator, Sequence Classification
        'model_name': 'google/electra-small-discriminator',
        'dataset': 'glue',
        'dataset_config': 'sst2',
        'train_subset_size': 10000, # Consistent with DistilBERT/ALBERT
        'batch_size': 64, # Increased
        'max_length': 128,
        'num_labels': 2,
        'max_epochs': 10,
        'learning_rate': 3e-5,
        'adam_epsilon': 1e-8,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0,
        'num_workers': 4,
    },
     'gpt_neo': { # Assuming 125M model, causal LM
        'model_name': 'EleutherAI/gpt-neo-125m',
        'dataset_name': 'wikitext', # Consistent with TinyLlama/BERT language data
        'train_subset_size': 1000000, # 1M tokens subset for smaller LM (~2000 blocks @ 512 seq)
        'batch_size': 16, # Increased
        'max_length': 512,
        'is_causal_lm': True,
        # gradient_accumulation_steps from COMMON_CONFIG (default 1)
        'max_epochs': 10, # Calibrate
        'learning_rate': 5e-5,
        'adam_epsilon': 1e-8,
        'weight_decay': 0.01,
        'max_grad_norm': 1.0,
        'num_workers': 2,
        'dataset_map_workers': 4,
        # 'stride' will be 512 (block_size) based on current tokenizing_and_grouping
    },
    'mistral': {
        # Very large model (7B). Training full thing on 4x A100 in 1hr on *any* significant data is unlikely without optimization (lora, quantization).
        # Keep configs very conservative for a brief benchmark.
        'precision_mode': 'mixed_bf16', # BF16 essential
        'model_name': 'mistralai/Mistral-7B-v0.1',
        'dataset_name': 'wikitext',
        'train_subset_size': 50000, # Extremely small subset for Mistral (50k tokens -> ~100 blocks)
        'batch_size': 1, # Small batch size
        'max_length': 128, # Shorter sequence length
        'is_causal_lm': True,
        'gradient_checkpointing': True, # Strongly recommended for memory
        'gradient_accumulation_steps': 32, # Large accumulation to compensate for small batch size
        'max_epochs': 1, # Realistically only 1 epoch (or fraction) is possible
        'learning_rate': 1e-5, # Lower LR
        'weight_decay': 0.1,
        'max_grad_norm': 1.0,
        'num_workers': 1,
         'dataset_map_workers': 4,
         'logging_steps': 1, # Log every 1 effective step
    },
    # 'elmo': { # ELMo is complex (bi-LSTM), might require custom setup not easily fitting Trainer
    #    'model_size': 'small',
    #    'dataset': 'wikitext2', # Needs tokenization similar to BERT?
    #    'batch_size': 32,
    #    'sequence_length': 128, # Input size
    #    'max_epochs': 3,
    # },
    'yolo': { # Needs custom train_yolo logic call
        'model_size': 'n',
        'dataset': 'coco_subset', # Data handling needs implementation/adapting for DDP DataLoader and COCO format
        'img_size': 640, # Common YOLO size, original used 416
        'batch_size': 32, # Batch size per GPU
        'max_epochs': 5, # Calibrate
        'num_workers': 2,
        'learning_rate': 0.01, # Typical YOLO LR
        'weight_decay': 0.0005,
        'optimizer': 'SGD', # YOLO often uses SGD
        'momentum': 0.937,
        'warmup_epochs': 3,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        # Need to handle YOLOLoss criterion creation in models/distributed/yolo.py
        # Need collate function for YOLO data loading
        # Gradient accumulation steps can be used here too if needed:
        'gradient_accumulation_steps': 2,
         'max_grad_norm': 10.0, # Typical high grad norm for YOLO
    },
    'unet': { # Needs custom train_unet logic call
        'dataset': 'oxford_pets', # Needs DDP DataLoader setup and image segmentation data loading
        'img_size': 256,
        'batch_size': 64, # Per-GPU batch size
        'max_epochs': 10, # Calibrate
        'num_workers': 2,
        'learning_rate': 0.001,
        'optimizer': 'Adam', # Or AdamW? Default Adam here
        'weight_decay': 1e-5,
        # Need to handle UNet Loss criterion creation (e.g., DiceLoss + CrossEntropy) in models/distributed/unet.py
        'scheduler': 'ReduceLROnPlateau', # UNet often uses this or step LR
        'lr_patience': 5,
         'max_grad_norm': 1.0,
    },
    'efficientnet': {
        'model_size': 'b0',
        'dataset': 'cifar10',
        # img_size from COMMON_CONFIG
        'batch_size': 128,
        'train_subset_size': 20000, # Consistent with VGG/ResNet
        'max_epochs': 20, # Calibrate
        'scheduler': 'cosine',
        'lr': 0.001, # EfficientNet default LR often lower than ResNet
        'weight_decay': 1e-5,
        'optimizer': 'AdamW', # Common for EfficientNet
        'num_workers': 2,
    }
}