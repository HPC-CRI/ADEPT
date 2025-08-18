# utils/distributed_trainer.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F # Needed for UNet loss interpolation
from torch.amp import autocast # Import autocast for mixed precision training
from torch.cuda.amp import GradScaler # Import GradScaler for mixed precision training
from torch.utils.data import DataLoader
import time
# Use cleanup_distributed from the same utils module
from utils.distributed_utils import cleanup_distributed, to_distributed_model, is_main_process, is_bf16_available
from utils.benchmark_utils import BenchmarkTracker
import numpy as np
from packaging import version # To check torch version for autocast dtype
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

class DistributedTrainer:
    def __init__(self, rank, world_size, model_name, model_size=None, precision_mode='fp32', config=None):
        self.rank = rank
        self.world_size = world_size
        self.model_name = model_name
        self.model_size = model_size
        self.precision_mode = precision_mode
        # Device is already set by setup_distributed which runs before Trainer init
        self.device = torch.device(f"cuda:{rank}")

        # Store the full config dictionary
        self.config = config if config is not None else {}

        # Initialize tracker only on the main process (rank 0)
        self.tracker = None
        if is_main_process(self.rank):
            self.tracker = BenchmarkTracker(model_name, model_size, save_dir=self.config.get('output_dir', './results'))
            print(f"Rank {self.rank}: BenchmarkTracker initialized.")

        if is_main_process(self.rank):
             print(f"Rank {self.rank}: DistributedTrainer initialized with precision_mode='{self.precision_mode}' on device {self.device}")


    def __del__(self):
        # The distributed process group cleanup is now handled by the calling entry function's finally block
        pass


    def prepare_dataloader(self, dataset, batch_size, num_workers=4, collate_fn=None, **kwargs):
        """Prepare a distributed dataloader."""
        # Create a distributed sampler
        # Pass seed from config for reproducibility across runs if shuffle=True
        seed = self.config.get('seed', 42)
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=kwargs.get('shuffle', True), # Default shuffle True for training
            seed=seed
        )

        # Create the dataloader
        # batch_size argument here is the PER-GPU batch size
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            pin_memory=kwargs.get('pin_memory', True),
            num_workers=num_workers,
            drop_last=kwargs.get('drop_last', True), # drop_last=True often needed for DDP to avoid hang
            persistent_workers=num_workers > 0,
            collate_fn=collate_fn,
            # Pass any other specific dataloader kwargs
            **kwargs.get('dataloader_kwargs', {})
        )

        if is_main_process(self.rank):
             print(f"Rank {self.rank}: Prepared DataLoader with batch_size={batch_size} (per GPU), num_workers={num_workers}, drop_last={kwargs.get('drop_last', True)}")

        return loader, sampler

    
    def prepare_yolo_dataloader(self, dataset, batch_size, num_workers=4, collate_fn=None, **kwargs):
        """Wrapper around prepare_dataloader for YOLO, ensures collate_fn is passed."""
        if is_main_process(self.rank): print("Warning: Using prepare_yolo_dataloader. Consider consolidating with prepare_dataloader.")
        return self.prepare_dataloader(dataset, batch_size, num_workers=num_workers, collate_fn=collate_fn, **kwargs)


    def prepare_model(self, model_name: nn.Module, **kwargs):
        """
        Moves base model to device and wraps with DistributedDataParallel.
        Handles DDP specific parameters.
        """
        if is_main_process(self.rank):
             print(f"Rank {self.rank}: Preparing model for DDP...")

        # Move the base model to the correct device BEFORE wrapping with DDP
        model = model_name.to(self.device)
        is_causal_lm = self.config.get('is_causal_lm', False)
        find_unused_params = kwargs.get('find_unused_parameters', False if is_causal_lm else True) # Default to False for Causal LMs

        ddp_model = DistributedDataParallel(
            model,
            device_ids=[self.rank],        # List of device IDs
            output_device=self.rank,      # Output device for gradient reductions
            find_unused_parameters=find_unused_params, # Handle based on model type/config
            # Other potential DDP args from config? E.g., bucket_cap_mb
        )

        if is_main_process(self.rank):
             print(f"Rank {self.rank}: Model wrapped with DDP. find_unused_parameters={find_unused_params}")

        # Gradient checkpointing enablement is handled *after* getting the DDP model in `train` method

        return ddp_model


    def train(self, model_name: nn.Module, train_loader: DataLoader, criterion: nn.Module = None,
              optimizer: optim.Optimizer = None, config: dict = None, sampler=None,
              scheduler=None, is_causal_lm=False): # is_causal_lm hint used for DDP find_unused_params

        # Use config stored in self.config (passed in init), merge if local config passed (though init preferred)
        if config is None: config = self.config
        else: self.config = config # Update trainer's config if a new one is passed (less common)

        model = self.prepare_model(model_name)

        # --- Enable Gradient Checkpointing ---
        # Enable checkpointing on the DDP-wrapped model if config asks for it
        # This often reduces memory but increases compute
        use_gradient_checkpointing = self.config.get('gradient_checkpointing', False)
        if use_gradient_checkpointing and hasattr(model, 'gradient_checkpointing_enable'):
             try:
                 # DDP models often delegate this to their module attribute, or handle it directly.
                 # Calling on the DDP model is standard.
                 if is_main_process(self.rank):
                     print(f"Rank {self.rank}: Attempting to enable gradient checkpointing...")
                 model.gradient_checkpointing_enable()
                 # Some models (especially CausalLMs) also require disabling cache
                 if hasattr(model, 'config') and hasattr(model.config, 'use_cache'): # Check model's config
                      model.config.use_cache = False
                      if is_main_process(self.rank):
                           print(f"Rank {self.rank}: Disabled model.config.use_cache due to gradient checkpointing.")
                 elif hasattr(model.module, 'config') and hasattr(model.module.config, 'use_cache'): # Check underlying module's config (common for HF DDP)
                     model.module.config.use_cache = False
                     if is_main_process(self.rank):
                          print(f"Rank {self.rank}: Disabled model.module.config.use_cache due to gradient checkpointing.")
                 elif is_main_process(self.rank):
                      print(f"Rank {self.rank}: Model/config has no 'use_cache' attribute to disable.")


                 if is_main_process(self.rank):
                    print(f"Rank {self.rank}: Gradient checkpointing ENABLED.")

             except Exception as e:
                 if is_main_process(self.rank):
                      print(f"Rank {self.rank}: Warning - Failed to enable gradient checkpointing or disable use_cache: {e}")
                 # Decide whether to halt or continue without checkpointing. For benchmark, warn and continue.
                 self.config['gradient_checkpointing'] = False # Update config so log intervals are calculated correctly
                 use_gradient_checkpointing = False


        # Use mixed precision context and scaler
        scaler = None # GradScaler is specifically for mixed_fp16
        autocast_ctx = None
        autocast_dtype = None # Default FP32

        if self.precision_mode == 'mixed_fp16':
            scaler = GradScaler()
            autocast_ctx = autocast(device_type='cuda', dtype=torch.float16, enabled=True)
            autocast_dtype = torch.float16
            if is_main_process(self.rank): print(f"Rank {self.rank}: Using mixed precision with FP16.")

        elif self.precision_mode == 'mixed_bf16':
             # Check BF16 availability before enabling autocast for BF16
             if is_bf16_available():
                  autocast_ctx = autocast(device_type='cuda', dtype=torch.bfloat16, enabled=True)
                  autocast_dtype = torch.bfloat16
                  # Scaler is typically NOT used with mixed_bf16, BF16 has a wider range.
                  # If issues arise, explore GradScaler(enabled=is_bf16_available()) but usually not needed.
                  if is_main_process(self.rank): print(f"Rank {self.rank}: Using mixed precision with BF16.")
             else:
                  # Fallback for mixed_bf16 if not available (already warned in main, trainer can print too)
                  if is_main_process(self.rank):
                      print(f"Rank {self.rank}: BF16 not available on this GPU. Falling back for '{self.precision_mode}'.")
                      # What to fall back to? Mixed FP16 if possible, else FP32.
                      if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7:
                            self.precision_mode = 'mixed_fp16'
                            scaler = GradScaler()
                            autocast_ctx = autocast(device_type='cuda', dtype=torch.float16, enabled=True)
                            autocast_dtype = torch.float16
                            if is_main_process(self.rank): print(f"Rank {self.rank}: Fell back to mixed precision with FP16.")
                      else:
                            self.precision_mode = 'fp32' # Fallback to FP32
                            autocast_ctx = autocast(device_type='cuda', enabled=False) # Explicitly disable autocast
                            autocast_dtype = None
                            if is_main_process(self.rank): print(f"Rank {self.rank}: Fell back to FP32.")
             pass # autocast_ctx initialized above based on BF16 availability

        elif self.precision_mode == 'tf32':
             # TF32 matmul precision is typically set globally via torch.set_float32_matmul_precision
             # setup_distributed should handle this. No autocast needed specifically for TF32, as it's 32-bit float path.
             autocast_ctx = autocast(device_type='cuda', enabled=False) # Ensure autocast is OFF for pure TF32
             autocast_dtype = None
             if is_main_process(self.rank): print(f"Rank {self.rank}: Running with TF32 enabled (global setting). No autocast.")

        elif self.precision_mode == 'fp32':
             autocast_ctx = autocast(device_type='cuda', enabled=False) # Ensure autocast is OFF for pure FP32
             autocast_dtype = None
             if is_main_process(self.rank): print(f"Rank {self.rank}: Running in FP32 mode.")
        else:
             raise ValueError(f"Unsupported precision_mode: {self.precision_mode}")


        # Start tracking if main process (Call .start() here for total time)
        if is_main_process(self.rank) and self.tracker:
            self.tracker.start() # Start the overall benchmark timer
            print(f"Starting distributed training of {self.model_name} ({self.model_size or ''}) on {self.world_size} GPU(s) with precision '{self.precision_mode}'")
            if scaler: print(f"Rank {self.rank}: Using torch.amp.GradScaler.")


        # Set model to training mode
        model.train()

        gradient_accumulation_steps = self.config.get('gradient_accumulation_steps', 1)
        log_interval_effective = self.config.get('log_interval', 10) # Log every N effective steps (optimizer steps)
        log_interval_batches = log_interval_effective * gradient_accumulation_steps # How many micro-batches per log
        max_epochs = self.config.get('max_epochs', 3)
        # max_batches_per_epoch = self.config.get('max_batches_per_epoch') # Optional limit


        optimizer.zero_grad() # Ensure gradients are zeroed before the first batch

        # Trackers for logging and metrics
        running_loss_sum_for_log = 0.0 # Sum of batch losses over the current log interval (before accumulation division)
        effective_steps_completed = 0 # Counts actual optimizer steps
        micro_batches_processed_in_interval = 0 # Counts micro-batches within the current logging interval


        try:
             for epoch in range(max_epochs):
                 # Set epoch for sampler for proper shuffling (important in distributed)
                 if sampler:
                     sampler.set_epoch(epoch + self.config.get('start_epoch', 0))

                 if is_main_process(self.rank):
                     print(f"\nStarting Epoch {epoch + 1}/{max_epochs} (effective step {effective_steps_completed + 1})")

                 epoch_start_time = time.time() # Start time for this epoch
                 log_interval_start_time = time.time() # Start time for the current logging interval


                 for i, batch in enumerate(train_loader):

                     # Move batch to device (handle dicts, lists, tuples)
                     if isinstance(batch, dict):
                         # Ensure tensors are on device, handle non-tensors like integers or strings if any
                         batch = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                         model_inputs = batch # Pass the dictionary to the model forward
                         labels = batch.get('labels') # Extract labels (common key in HF datasets)

                     elif isinstance(batch, (list, tuple)) and len(batch) >= 1:
                         # Assume first element is input, second (if exists and is Tensor) is label
                         # If tuple is longer, model forward might take other positional args
                         # Let's simplify: only support (inputs, labels) tuple for non-dict case
                         if len(batch) > 2:
                              if is_main_process(self.rank):
                                   print(f"Rank {self.rank}: Warning - Tuple batch has {len(batch)} elements, expected <= 2. Only using first two (inputs, labels).")

                         model_inputs = batch[0].to(self.device, non_blocking=True)
                         labels = batch[1].to(self.device, non_blocking=True) if len(batch) > 1 and isinstance(batch[1], torch.Tensor) else None

                     else:
                         raise ValueError(f"Rank {self.rank}: Unsupported batch format: {type(batch)}. Expected dict or list/tuple.")


                     # --- Forward Pass & Loss Calculation with Precision Context ---
                     with autocast_ctx: # Use the configured autocast context (FP16, BF16, or disabled)
                         # Forward pass - handle dict vs tensor input to the model
                         if isinstance(model_inputs, dict):
                              outputs = model(**model_inputs)
                         else: # Assume tensor input like standard vision models
                              outputs = model(model_inputs)

                         # Calculate loss - Robust logic
                         current_loss = None # Variable to hold the calculated loss for this micro-batch

                         # Option 1: Use the provided criterion if labels are available
                         if criterion is not None and labels is not None:
                             try:
                                 # Check common HF output structures with logits
                                 if hasattr(outputs, 'logits'):
                                     current_loss = criterion(outputs.logits, labels)
                                 # Check common vision/standard model tensor output
                                 elif isinstance(outputs, torch.Tensor):
                                     current_loss = criterion(outputs, labels)
                                 else:
                                      # Still got criterion and labels but output is weird? Log and error.
                                      raise TypeError(f"Rank {self.rank}: Unsupported output type ({type(outputs).__name__}) for provided criterion ({type(criterion).__name__}) with labels.")
                             except Exception as crit_error:
                                 # Catch errors specifically in the criterion call for clarity
                                  raise RuntimeError(f"Rank {self.rank}: Error during criterion loss calculation for batch {i}: {crit_error}") from crit_error

                         # Option 2: If no external criterion, check if the model's output includes loss directly
                         elif hasattr(outputs, 'loss') and outputs.loss is not None:
                             # This covers HF models where labels were passed in **batch
                              current_loss = outputs.loss

                         # Option 3: Cannot calculate loss
                         if current_loss is None:
                             # This only happens if no criterion is given, model doesn't return .loss,
                             # or labels are missing for a criterion-based task.
                             output_type = type(outputs).__name__
                             outputs_have = [name for name in ['loss', 'logits', 'prediction_logits'] if hasattr(outputs, name)]
                             labels_present = labels is not None
                             criterion_present = criterion is not None

                             error_msg = f"Rank {self.rank}: Cannot calculate loss for batch {i} (model '{self.model_name}'):\n" \
                                         f"  Model output type: {output_type}\n" \
                                         f"  Outputs have attributes: {outputs_have}\n" \
                                         f"  Labels available: {labels_present}\n" \
                                         f"  Criterion provided: {criterion_present}\n" \
                                         f"Expected: 1) outputs.loss available OR 2) criterion and labels provided (compatible with outputs/labels)."

                             # Add common suggestions
                             if not labels_present:
                                  error_msg += "\nSuggestion: Batch does not seem to contain 'labels'. Ensure dataset/dataloader provides them if a criterion or model expects them."
                             if not hasattr(outputs, 'loss') and not criterion_present:
                                  error_msg += "\nSuggestion: Model output has no '.loss' attribute, and no external criterion was provided."

                             raise ValueError(error_msg)


                     # Scale the loss for FP16 mixed precision before division
                     if scaler:
                          current_loss = scaler.scale(current_loss)


                     # --- Backward Pass and Gradient Accumulation ---
                     # Accumulate gradients: divide the scaled loss by the number of accumulation steps
                     # .backward() calculates gradients; loss /= gas means we're accumulating mean gradient over gas steps
                     accum_loss = current_loss / gradient_accumulation_steps
                     accum_loss.backward() # Calculate gradients

                     # Accumulate raw loss item for logging average over interval
                     # Use the loss *before* scaling/division for summing up the raw batch loss for logging clarity
                     # Or, use the `current_loss` *after* scaling (if scaler active) but *before* accumulation division
                     # Let's use the current_loss value before accumulation division for clarity in logs.
                     running_loss_sum_for_log += current_loss.item() # Accumulate the *original* batch loss item


                     # Count batches for logging/stepping
                     micro_batches_processed_in_interval += 1


                     # --- Optimizer Step (Effective Step) ---
                     # Perform optimizer step and scheduler step every `gradient_accumulation_steps` batches
                     # or after the last batch if not a full window
                     is_last_batch = i == len(train_loader) - 1
                     if (i + 1) % gradient_accumulation_steps == 0 or is_last_batch:
                          # We only step optimizer if we processed at least one micro-batch in this window
                          # and either it's a full accumulation window or the very last partial one
                          if micro_batches_processed_in_interval > 0:

                             # Perform gradient clipping (only needed when accumulation window finishes)
                             max_grad_norm = self.config.get('max_grad_norm')
                             if max_grad_norm is not None:
                                  # Unscale gradients *before* clipping if using a scaler
                                  if scaler:
                                       scaler.unscale_(optimizer)
                                  torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

                             # Optimizer step: apply gradients
                             if scaler:
                                  scaler.step(optimizer) 
                                  scaler.update()
                             else:
                                  optimizer.step() 

                             # Scheduler step (for schedulers that step per *optimizer step*)
                             # Example: OneCycleLR
                             if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                                scheduler.step() # OneCycleLR steps after each optimizer step


                             optimizer.zero_grad() 


                             # Increment the count of completed effective steps (optimizer steps)
                             effective_steps_completed += 1

                             # --- Log and Track Metrics ---
                             # Log progress every N effective steps, as defined by log_interval_effective
                             if effective_steps_completed > 0 and effective_steps_completed % log_interval_effective == 0: 
                                 log_interval_duration = time.time() - log_interval_start_time

                                 num_effective_steps_in_interval = log_interval_effective # Usually this
                                 # For the very last partial interval before epoch ends, it might be less
                                 if effective_steps_completed % log_interval_effective != 0: # This only happens on the very last interval potentially
                                      num_effective_steps_in_interval = effective_steps_completed % log_interval_effective
                                 # Need the *sum* of the `current_loss.item()` *before* div by GAS over the log interval. `running_loss_sum_for_log` does that.
                                 # To get average loss per effective step, divide by number of steps:
                                 avg_loss_per_step_in_interval = running_loss_sum_for_log / num_effective_steps_in_interval if num_effective_steps_in_interval > 0 else 0 # Avoid division by zero

                                 # Total samples processed in the logging interval
                                 # Num micro batches = steps_in_interval * GAS (usually log_interval_effective * GAS)
                                 samples_in_interval = micro_batches_processed_in_interval * self.config['batch_size'] * self.world_size
                                 samples_per_second = samples_in_interval / log_interval_duration if log_interval_duration > 0 else 0


                                 # Get current learning rate
                                 current_lr = None
                                 if scheduler is not None:
                                     if hasattr(scheduler, 'get_last_lr'):
                                          current_lr = scheduler.get_last_lr()[0]
                                     elif hasattr(optimizer, 'param_groups') and optimizer.param_groups:
                                          current_lr = optimizer.param_groups[0]['lr']
                                 elif hasattr(optimizer, 'param_groups') and optimizer.param_groups:
                                      current_lr = optimizer.param_groups[0]['lr']

                                 # Log message construction
                                 log_message = f'Epoch: {epoch + 1}/{max_epochs}, Batch: {i + 1}/{len(train_loader)}, Step: {effective_steps_completed}, ' \
                                               f'Loss (Avg {log_interval_effective} steps): {avg_loss_per_step_in_interval:.4f}'

                                 if current_lr is not None:
                                     log_message += f', LR: {current_lr:.6f}'
                                     metrics_for_tracker = {'loss': avg_loss_per_step_in_interval, 'lr': current_lr} # Metrics for tracker
                                 else:
                                     metrics_for_tracker = {'loss': avg_loss_per_step_in_interval} # Metrics for tracker

                                 log_message += f', Speed: {samples_per_second:.2f} samples/sec'

                                 if is_main_process(self.rank):
                                      print(log_message)
                                      self.tracker.log_batch(log_interval_duration, metrics_for_tracker)


                                 # Reset for next logging interval
                                 running_loss_sum_for_log = 0.0
                                 micro_batches_processed_in_interval = 0
                                 log_interval_start_time = time.time() # Start timer for the *next* interval

                 # End of batch loop for this epoch


                 # Step the scheduler at the end of each epoch (if not batch-based like OneCycleLR)
                 if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                      epoch_total_loss_sum_local = running_loss_sum_for_log # This captures the last partial interval loss

                      # Simplified: Step epoch-based schedulers
                      if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                           approx_epoch_loss = running_loss_sum_for_log / micro_batches_processed_in_interval if micro_batches_processed_in_interval > 0 else 0 # Avg loss in the very last batch/interval
                           # Or simply pass 0 for metric if stepping is required
                           try:
                              scheduler.step(approx_epoch_loss) # Step ReduceLROnPlateau
                              if is_main_process(self.rank): print(f"Rank {self.rank}: Stepped ReduceLROnPlateau with approx loss {approx_epoch_loss:.4f}")
                           except TypeError:
                                if is_main_process(self.rank): print(f"Rank {self.rank}: Warning - Scheduler requires metric but None provided or calc failed. Skipping step.")
                                pass

                      else: # e.g., StepLR, MultiStepLR, CosineAnnealingLR - step based on epoch number implicitly
                           scheduler.step()
                           if is_main_process(self.rank) and scheduler is not None:
                                lr_after_step = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else optimizer.param_groups[0]['lr']
                                print(f"Rank {self.rank}: Stepped scheduler. Current LR: {lr_after_step:.6f}")


                 epoch_end_time = time.time()
                 epoch_duration = epoch_end_time - epoch_start_time
                 if is_main_process(self.rank):
                      print(f"Epoch {epoch + 1}/{max_epochs} finished in {epoch_duration:.2f} seconds.")
                      # Also print throughput for the epoch
                      epoch_total_samples = len(train_loader) * self.config['batch_size'] * self.world_size
                      epoch_samples_per_second = epoch_total_samples / epoch_duration if epoch_duration > 0 else 0
                      print(f"Rank {self.rank}: Epoch throughput: {epoch_samples_per_second:.2f} samples/sec")


                 # Synchronize all processes at the end of the epoch
                 dist.barrier()

             # End of epoch loop

        except Exception as e:
            # Catch *any* exception during training loops (epoch or batch)
            if is_main_process(self.rank):
               print(f"Rank {self.rank}: An error occurred during training:")
               import traceback
               traceback.print_exc()
               
            try:
                 dist.barrier() # Attempt sync after error
            except:
                 if is_main_process(self.rank): print(f"Rank {self.rank}: Barrier failed after error.")
            return None


        # --- Training Completed ---
        # End tracking and save results on the main process
        final_results_file = None
        if is_main_process(self.rank) and self.tracker:
             total_training_time = self.tracker.end()
             final_results_file = self.tracker.save_results(self.config) # Pass the stored config for saving
             print(f"Rank {self.rank}: {self.model_name} training completed in {total_training_time:.2f} seconds")

        dist.barrier() # Ensure all ranks wait here

        # Return the result file path (only non-None on rank 0)
        return final_results_file


    def train_unet(self, model, train_loader, criterion, optimizer, config, sampler=None, scheduler=None):
         """Run distributed training for UNet model using trainer utilities."""
         # Ensure the base model is passed, and it gets DDP-wrapped here
         model = self.prepare_model(model) # DDP wrap the model

         # Use mixed precision if configured
         scaler = torch.amp.GradScaler() if self.precision_mode == 'mixed_fp16' else None
         autocast_dtype = None
         if 'mixed' in self.precision_mode:
             if 'fp16' in self.precision_mode:
                  autocast_dtype = torch.float16
             elif 'bf16' in self.precision_mode and is_bf16_available():
                  autocast_dtype = torch.bfloat16


         # Start tracking if main process
         if is_main_process(self.rank) and self.tracker:
             self.tracker.start()
             print(f"Starting distributed training of {self.model_name} on {self.world_size} GPUs with {self.precision_mode}")


         # Set model to training mode
         model.train()

         gradient_accumulation_steps = config.get('gradient_accumulation_steps', 1)
         log_interval = config.get('log_interval', 10)
         max_epochs = config.get('max_epochs', 1) # UNet configs might override this

         optimizer.zero_grad()

         # Training loop
         try:
             for epoch in range(max_epochs):
                 # Set epoch for sampler
                 if sampler:
                     sampler.set_epoch(epoch + config.get('start_epoch', 0))

                 if is_main_process(self.rank):
                      print(f"\nStarting Epoch {epoch + 1}/{max_epochs}")

                 epoch_start_time = time.time()
                 batch_start_time = time.time() # For tracking logging interval duration

                 running_loss = 0.0
                 total_batches_processed = 0

                 for i, batch in enumerate(train_loader):
                     step_start_time = time.time() # Time for this effective step/accumulation window

                     # Assuming batch is (inputs, labels) for UNet
                     if not isinstance(batch, (list, tuple)) or len(batch) < 2:
                         raise ValueError(f"UNet training expects batch as (inputs, labels), got {type(batch)}")

                     inputs, labels = batch[0], batch[1]
                     inputs = inputs.to(self.device, non_blocking=True)
                     labels = labels.to(self.device, non_blocking=True)

                     # Mixed precision forward pass
                     with torch.amp.autocast(device_type='cuda', dtype=autocast_dtype, enabled=scaler is not None):
                         outputs = model(inputs)

                         # UNet output is often a dict with 'out' key
                         if isinstance(outputs, dict) and 'out' in outputs:
                             outputs = outputs['out']
                         elif not isinstance(outputs, torch.Tensor):
                              raise ValueError(f"UNet model output expected Tensor or dict with 'out', got {type(outputs)}")

                         # Labels need processing for CrossEntropyLoss
                         # Remove channel dim if present and convert to long
                         labels_processed = labels.squeeze(1).long() if labels.ndim == 4 and labels.shape[1] == 1 else labels.long()

                         # Ensure output spatial dimensions match label spatial dimensions
                         if outputs.shape[-2:] != labels_processed.shape[-2:]:
                            # print(f"Rank {self.rank}: Warning - resizing outputs {outputs.shape[-2:]} to match labels {labels_processed.shape[-2:]}")
                            outputs = F.interpolate(outputs, size=labels_processed.shape[-2:], mode='bilinear', align_corners=False)


                         loss = criterion(outputs, labels_processed)


                     # Scale loss
                     if scaler:
                         loss = scaler.scale(loss)

                     accum_loss = loss / gradient_accumulation_steps
                     accum_loss.backward()


                     # Step optimizer and scheduler
                     if (i + 1) % gradient_accumulation_steps == 0 or i == len(train_loader) - 1:
                          # Gradient clipping
                          if config.get('max_grad_norm') is not None:
                              if scaler:
                                   scaler.unscale_(optimizer)
                              torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('max_grad_norm'))

                          # Optimizer step
                          if scaler:
                               scaler.step(optimizer)
                               scaler.update()
                          else:
                               optimizer.step()

                          # Scheduler step
                          if scheduler is not None:
                               if isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                                    scheduler.step()
                               elif isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                                     pass # Handled below
                               else:
                                    pass # Handled below


                          optimizer.zero_grad() # Zero gradients after step

                          # Track metrics on main process for this effective step
                          if is_main_process(self.rank) and self.tracker:
                                logged_loss = accum_loss.item()
                                # Time this accumulation window duration
                                batch_duration = time.time() - batch_start_time
                                log_steps_count = gradient_accumulation_steps if (i + 1) % gradient_accumulation_steps == 0 else (i + 1) % gradient_accumulation_steps # Tricky for last partial window
                                avg_batch_time_in_window = batch_duration / log_steps_count if log_steps_count > 0 else batch_duration # Average time per micro-batch

                                # Total samples processed in this accumulation window
                                samples_in_window = log_steps_count * config['batch_size'] * self.world_size
                                samples_per_second_in_window = samples_in_window / batch_duration if batch_duration > 0 else 0

                                # Metrics to log - loss should be the value after summing gradients
                                metrics = {'loss': logged_loss} # Log average loss over accumulation steps
                                if scheduler is not None:
                                     current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else optimizer.param_groups[0]['lr']
                                     metrics['lr'] = current_lr

                                # Update running loss for logging interval (sum the accumulated avg loss)
                                running_loss += logged_loss
                                total_batches_processed += log_steps_count # Sum number of micro-batches

                                if (i + 1) % log_interval == 0 or i == len(train_loader) - 1:
                                      log_duration = time.time() - batch_start_time # Time for the full logging window (i+1 - prev_i)
                                      # Log stats averaged over the log_interval accumulation steps
                                      steps_in_log_interval = total_batches_processed # How many micro-batches since last log?
                                      avg_loss_over_interval = running_loss / (total_batches_processed / gradient_accumulation_steps) if total_batches_processed > 0 else 0 # Avg loss over this window, using ACCUMULATED loss
                                      total_samples_in_interval = total_batches_processed * config['batch_size'] * self.world_size
                                      samples_per_second = total_samples_in_interval / log_duration if log_duration > 0 else 0

                                      log_message = f'Epoch: {epoch + 1}/{max_epochs}, Batch: {i + 1}/{len(train_loader)}, Step: {total_batches_processed // gradient_accumulation_steps}, ' \
                                                   f'Loss (Avg {log_interval // gradient_accumulation_steps} steps): {avg_loss_over_interval:.4f}'

                                      if scheduler is not None:
                                           log_message += f', LR: {metrics["lr"]:.6f}'
                                      log_message += f', Speed: {samples_per_second:.2f} items/sec'

                                      print(log_message)

                                      self.tracker.log_batch(log_duration / log_interval, metrics) # Log avg time per batch in interval, and the metrics *from the last step*? Need clarification
                                      running_loss = 0.0
                                      total_batches_processed = 0
                                      batch_start_time = time.time() # Reset interval timing

                 # End of batch loop for this epoch

             # Step the scheduler at the end of each epoch if it's not OneCycleLR
             if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                  if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                       epoch_avg_loss = running_loss / (i + 1) if i >= 0 else 0 # This avg is likely wrong due to log interval reset
                       scheduler.step(epoch_avg_loss) # Pass a metric
                  else:
                       scheduler.step()

             epoch_end_time = time.time()
             epoch_duration = epoch_end_time - epoch_start_time
             if is_main_process(self.rank):
                  print(f"Epoch {epoch + 1}/{max_epochs} finished in {epoch_duration:.2f} seconds.")

             # Synchronize after epoch
             dist.barrier()

         except Exception as e:
             if is_main_process(self.rank):
                print(f"Error in rank {self.rank} during UNet training: {e}")
                import traceback
                traceback.print_exc()
             # Barrier here to make sure all ranks either errored or finished gracefully
             dist.barrier()
             return None # Indicate failure/no result file


         # End tracking and save results on main process
         final_results_file = None
         if is_main_process(self.rank) and self.tracker:
             total_training_time = self.tracker.end() # Stops timer, calculates total_time
             final_results_file = self.tracker.save_results(config)
             print(f"{self.model_name} training completed in {total_training_time:.2f} seconds")

         # Wait for main process to finish saving
         dist.barrier() # This is already after epoch barrier, redundant but safe
         return final_results_file


