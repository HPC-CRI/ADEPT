# models/distributed/elmo.py

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from elmo import ELMoModel  # Import the base ELMo model


class DistributedELMo:
    """Distributed wrapper for ELMo language model."""
    
    def __init__(self, config, local_rank):
        """
        Initialize distributed ELMo model.
        
        Args:
            config: Model configuration dictionary
            local_rank: Local GPU rank for distributed training
        """
        self.config = config
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        
        # Create base model
        self.model = ELMoModel(
            vocab_size=config.get('vocab_size', 30000),
            embedding_dim=config.get('embedding_dim', 256),
            hidden_dim=config.get('hidden_dim', 1024),
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.1)
        )
        
        # Move model to GPU
        self.model.to(self.device)
        
        # Wrap model with DDP
        self.model = DDP(
            self.model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=config.get('find_unused_parameters', False)
        )
        
        # Initialize optimizer with gradient accumulation
        self.learning_rate = config.get('learning_rate', 0.001)
        self.grad_accum_steps = config.get('grad_accum_steps', 1)
        self.current_step = 0
        
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            betas=(config.get('beta1', 0.9), config.get('beta2', 0.999)),
            eps=config.get('eps', 1e-8),
            weight_decay=config.get('weight_decay', 0.01)
        )
        
        # Learning rate scheduler 
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.learning_rate,
            total_steps=config.get('total_steps', 100000),
            pct_start=config.get('pct_start', 0.05),
            anneal_strategy='cos'
        )
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
    
    def train_step(self, batch):
        """
        Execute a single training step.
        
        Args:
            batch: A dictionary containing 'input_ids', 'attention_mask'
            
        Returns:
            dict: Dictionary with loss information
        """
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        target_ids = batch.get('target_ids', input_ids[:, 1:]).to(self.device)
        
        # Forward pass
        outputs = self.model(input_ids, attention_mask)
        logits = outputs['logits']
        
        # Shift logits and target_ids for next token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = target_ids.contiguous()
        
        # Calculate loss
        loss = self.criterion(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        
        # Normalize loss for gradient accumulation
        loss = loss / self.grad_accum_steps
        
        # Backward pass
        loss.backward()
        
        # Update weights if at accumulation step
        self.current_step += 1
        if self.current_step % self.grad_accum_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                max_norm=self.config.get('max_grad_norm', 1.0)
            )
            
            # Optimizer and scheduler steps
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        # Detach loss for returning
        return {
            'loss': loss.item() * self.grad_accum_steps,
            'perplexity': torch.exp(loss * self.grad_accum_steps).item()
        }
    
    def save_checkpoint(self, path, epoch, metrics=None):
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
            epoch: Current epoch
            metrics: Evaluation metrics
        """
        if self.local_rank == 0:  # Only save on rank 0
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.module.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict(),
                'metrics': metrics,
                'current_step': self.current_step
            }
            torch.save(checkpoint, path)
            print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path):
        """
        Load model from checkpoint.
        
        Args:
            path: Path to load checkpoint from
            
        Returns:
            int: Epoch number
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_step = checkpoint['current_step']
        print(f"Checkpoint loaded from {path}")
        return checkpoint['epoch']
    
    def eval_mode(self):
        """Set model to evaluation mode."""
        self.model.eval()
    
    def train_mode(self):
        """Set model to training mode."""
        self.model.train()