# utils/distributed_utils.py
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def setup_distributed(rank, world_size, backend='nccl', init_method='env://', precision_mode='fp32'):
    """Initialize distributed training environment and set device/precision."""
    # Set device for this process
    os.environ['RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    # MASTER_ADDR and MASTER_PORT are expected to be set before spawn

    # Ensure backend is compatible with device type (nccl for GPUs)
    assert torch.cuda.is_available(), "Distributed training requires GPUs"
    torch.cuda.set_device(rank)

    # Initialize the distributed environment
    dist.init_process_group(backend=backend, init_method=init_method,
                            world_size=world_size, rank=rank)

    # --- Precision Settings ---
    # Control TF32 behavior (default 'high' on Ampere+ means enabled)
    # Setting explicitly can be helpful
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8: # Ampere or newer
         if precision_mode == 'tf32':
             torch.set_float32_matmul_precision('high') # Explicitly enable TF32
             if rank == 0: print(f"Rank {rank}: Enabled TF32 precision.")
         else:
             # Set to 'medium' or 'lowest' if not explicitly requested, though 'high' is default.
             # The torch.set_float32_matmul_precision docs imply 'high' for bf16/fp16 mixed training too.
             # Keep it 'high' or rely on default unless specifically wanting FP32 without TF32.
             # For our 3 modes:
             # FP32: Don't force TF32 ('highest' uses it, 'high' might depending on context) - simplest is default or 'high' if perf matters.
             # TF32: Set 'high'
             # Mixed: torch.autocast handles matmul/convolution dtype, still rely on default TF32 for others, 'high' is fine.
             # Let's stick to 'high' if precision_mode isn't 'fp32', which is close to PyTorch's default.
             if rank == 0 and precision_mode == 'fp32':
                  # How to ensure *no* TF32 for FP32? Setting lowest might do it but hits perf.
                  # Default high usually allows TF32 matmuls unless tensors are explicitly FP32 and autocast is off.
                  # Trust default or explicit high for TF32/mixed. Do nothing explicit for pure FP32.
                  #   pass # rely on default, tf32 can still occur
                  torch.set_float32_matmul_precision('highest') # Explicitly enable FP32
             elif torch.cuda.is_bf16_supported(): # Only print for relevant hardware
                   if rank == 0 and precision_mode != 'fp32':
                       # For A100/BF16, high precision allows TF32 alongside mixed.
                       # Explicitly setting high for TF32 and Mixed seems appropriate.
                       # Default is often 'high' anyway, so maybe nothing needed unless we want 'medium' for some reason.
                       # Let's explicitly set 'high' for TF32 and Mixed on supported hardware.
                       torch.set_float32_matmul_precision('medium') # May already be default 'high' on A100/V100
                       # print(f"Rank {rank}: Setting float32_matmul_precision to 'medium' for {precision_mode}.")
                   pass # PyTorch default often handles TF32 well with these modes

    if rank == 0:
        print(f"Rank {rank}/{world_size} distributed setup complete.")
        print(f"Using backend: {backend}, init_method: {init_method}, precision_mode: {precision_mode}")
        print(f"torch.get_float32_matmul_precision(): {torch.get_float32_matmul_precision()}") # Requires newer PyTorch


def cleanup_distributed():
    """Cleanup the distributed environment."""
    if dist.is_initialized():
        dist.destroy_process_group()
        # print(f"Rank {dist.get_rank()}/{dist.get_world_size()} distributed cleanup complete.")


def to_distributed_model(model, device, config=None):
    """Wrap model with DistributedDataParallel and apply post-wrap config."""
    if config is None: config = {}

    # Move model to device before wrapping
    model = model.to(device)

    # Enable gradient checkpointing if configured and model supports it
    # Accessing config inside utils function is slightly less clean than doing it in trainer,
    # but putting it after the .to(device) and before/after DDP wrap is the right timing.
    # Let's move this logic into the Trainer's train/prepare_model sequence instead.

    ddp_model = DistributedDataParallel(
        model,
        device_ids=[device],
        output_device=device,
        # Add find_unused_parameters=False here if config['is_causal_lm'] is True
        # Or if model type indicates it. This logic should be driven by model type.
        # Let's put this arg back in the Trainer's prepare_model if it was removed earlier
        # and is still needed for HF causal LMs.
        # Add default or config driven find_unused_parameters
        find_unused_parameters = config.get('find_unused_parameters', True) # Default True
        # Or derive based on model type inside the trainer
    )
    return ddp_model



def is_main_process(rank):
    """Check if the current process is the main (rank 0) process."""
    return rank == 0 # For DDP initialized with rank 0 as main

# Use dist.barrier() from torch.distributed as needed

# Add BF16 check utility
def is_bf16_available():
    """Check if BF16 is available (requires CUDA compute capability >= 8.0)."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


# def get_distributed_sampler(dataset, rank, world_size):
#     """Create a DistributedSampler for the dataset"""
#     from torch.utils.data.distributed import DistributedSampler
#     return DistributedSampler(
#         dataset, 
#         num_replicas=world_size,
#         rank=rank,
#         shuffle=True,
#         seed=42
#     )

