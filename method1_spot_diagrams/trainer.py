import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import tqdm
import time
import os
from utils.dataloader import unnormalize

class Trainer:
    def __init__(self, model, learning_rate, device="cuda", lr_scheduler_patience=5, lr_scheduler_factor=0.1):
        """
        Initialize the trainer for DataLoader-based training.
        
        Args:
            model (nn.Module): The neural network model to train
            learning_rate (float): Learning rate for the optimizer
            device (str): Device to use for training ('cuda' or 'cpu')
            lr_scheduler_patience (int): Patience for the learning rate scheduler
            lr_scheduler_factor (float): Factor to reduce learning rate by when plateau is detected
        """
        self.model = model
        self.device = device
        self.loss_fn = nn.MSELoss() 
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=lr_scheduler_patience, factor=lr_scheduler_factor)
        self.train_losses = []
        self.val_losses = []
        self.real_mae_list = []
        self.real_max_error_list = []
        self.real_trans_mae_list = []
        self.real_rot_mae_list = []
    

    def train_epoch(self, train_loader, debug=False):
        """
        Train the model for one epoch using a DataLoader.
        
        Args:
            train_loader (DataLoader): DataLoader for training data
            debug (bool): Whether to print detailed debug information
                
        Returns:
            float: Average training loss for the epoch
        """   
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        batch_losses = []
        
        # Train in batches using the DataLoader
        with tqdm.tqdm(train_loader, unit="batch", mininterval=0) as bar:
            bar.set_description("Training")
            for batch_idx, (X_batch, y_batch) in enumerate(bar):
                self.model.train() # Ensure model is in training mode
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(X_batch)
                
              
                # Calculate loss using the *normalized* output and the *normalized* target
                loss = self.loss_fn(outputs, y_batch) 
                loss.backward()
                # Clip gradients to prevent exploding gradients
                self.optimizer.step()

                loss_val = loss.item()
                batch_losses.append(loss_val)
                total_loss += loss_val
                num_batches += 1
                
                # Update progress bar
                bar.set_postfix(mse=loss_val)
                
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        if debug:
            print(f"Epoch complete: Average Loss = {avg_loss}")
        return avg_loss
    
    def evaluate(self, data_loader):
        """
        Evaluate the model on the given data using a DataLoader.
        
        Args:
            data_loader (DataLoader): DataLoader for evaluation data
            
        Returns:
            float: Average loss on the evaluation data
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for X_batch, y_batch in tqdm.tqdm(data_loader, desc="Evaluating"):
                # Move batch to device
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                # Forward pass
                y_pred = self.model(X_batch)
                loss = self.loss_fn(y_pred, y_batch)
                
                # Accumulate loss
                total_loss += loss.item()
                num_batches += 1
        
        # Calculate average loss
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    def real_scale_evaluation(self, model, val_loader, device):
        """
        Evaluate model predictions in real-world (unnormalized) scale using MAE and max absolute error.
        Separately computes translational (first 3/5) and rotational (last 2/5) MAE.

        Args:
            model (nn.Module): Trained model
            val_loader (DataLoader): Validation data loader
            device (str): Torch device

        Returns:
            dict: Dictionary with 'mae_real', 'max_error_real', 'mae_trans_mm', 'mae_rot_deg' keys
        """
        if not hasattr(val_loader.dataset, 'output_mean') or not hasattr(val_loader.dataset, 'output_std'):
            print("Validation dataset is missing output normalization stats.")
            return {}

        model.eval()
        mae_total = 0.0
        max_error = 0.0
        count = 0

        translational_mae = 0.0
        rotational_mae = 0.0
        trans_count = 0
        rot_count = 0

        with torch.no_grad():
            for X_batch, y_batch_norm in val_loader:
                X_batch = X_batch.to(device)
                y_batch_norm = y_batch_norm.to(device)
                y_pred_norm = model(X_batch)

                mean = torch.tensor(val_loader.dataset.output_mean, device=device, dtype=y_pred_norm.dtype)
                std = torch.tensor(val_loader.dataset.output_std, device=device, dtype=y_pred_norm.dtype)
                std = torch.clamp(std, min=1e-8)

                y_pred = unnormalize(y_pred_norm, mean, std)
                y_true = unnormalize(y_batch_norm, mean, std)

                abs_error = torch.abs(y_pred - y_true)
                mae_total += torch.sum(abs_error).item()
                max_error = max(max_error, torch.max(abs_error).item())
                count += y_pred.numel()

                # Split into translational and rotational parts
                num_outputs = y_pred.shape[1]
                split_idx = int(num_outputs * 3 / 5)
                trans_error = abs_error[:, :split_idx]
                rot_error = abs_error[:, split_idx:]

                translational_mae += torch.sum(trans_error).item()
                rotational_mae += torch.sum(rot_error).item()
                trans_count += trans_error.numel()
                rot_count += rot_error.numel()

        mae_avg = mae_total / count
        trans_mae_avg = translational_mae / trans_count if trans_count > 0 else 0.0
        rot_mae_avg = rotational_mae / rot_count if rot_count > 0 else 0.0

        print(f"[Real-Scale Eval] MAE: {mae_avg:.6f}, Max Error: {max_error:.6f}")
        print(f"[Translational MAE] (mm): {trans_mae_avg:.6f}")
        print(f"[Rotational MAE] (deg): {rot_mae_avg:.6f}")

        return {
            'mae_real': mae_avg,
            'max_error_real': max_error,
            'mae_trans_mm': trans_mae_avg,
            'mae_rot_deg': rot_mae_avg
        }

    def train(self, train_loader, val_loader, n_epochs, checkpoint_interval, model_path, start_epoch=0, debug=False):
        """
        Train the model for multiple epochs using DataLoaders.
        
        Args:
            train_loader (DataLoader): DataLoader for training data
            val_loader (DataLoader): DataLoader for validation data
            n_epochs (int): Number of epochs to train
            checkpoint_interval (int): Interval for saving checkpoints
            model_path (str): Path to save the model
            start_epoch (int, optional): Starting epoch (for resuming training). Defaults to 0.
            debug (bool): Whether to print detailed debug information
            
        Returns:
            tuple: Training and validation losses
        """
        best_val_loss = float('inf')
        
        for epoch in range(start_epoch, n_epochs):
            epoch_start_time = time.time()
            
            # Evaluate on validation set
            val_loss = self.evaluate(val_loader)

            # Train for one epoch
            print(f"Epoch {epoch+1}/{n_epochs}")
            train_loss = self.train_epoch(train_loader, debug=debug)
            
            
            
            #Step the scheduler with the training loss
            if self.scheduler is not None:
                self.scheduler.step(train_loss)
            
            # Record losses
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # Print epoch summary
            epoch_time = time.time() - epoch_start_time
            print(f"Epoch {epoch+1}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, Time: {epoch_time:.2f}s")
            
            # Debug: Print one prediction vs target from validation set
            if debug and val_loader is not None and len(val_loader) > 0:
                self.model.eval() # Ensure model is in eval mode
                with torch.no_grad():
                    # Get the first sample from the validation set
                    X_sample, y_sample_normalized = next(iter(val_loader))
                    X_sample = X_sample.to(self.device)
                    y_sample_normalized = y_sample_normalized.to(self.device)
                    
                    # Get raw model output
                    output_raw = self.model(X_sample)
                    
                    # Get normalization stats from validation dataset
                    mean = torch.tensor(self.val_loader.dataset.output_mean, device=self.device, dtype=output_raw.dtype)
                    std = torch.tensor(self.val_loader.dataset.output_std, device=self.device, dtype=output_raw.dtype)
                    std = torch.clamp(std, min=1e-8) # Prevent division by zero
                    
                    # Normalize the raw output
                    output_normalized = (output_raw.squeeze(0) - mean) / std # Remove batch dim
                    
                    # Denormalize prediction and target
                    pred_denormalized = output_normalized * std + mean
                    target_denormalized = y_sample_normalized * std + mean
                    
                    print(f"--- Epoch {epoch+1} Sample Prediction (Denormalized) ---")
                    print(f"  Pred (Top 10): {pred_denormalized.cpu().numpy()[:10]}")
                    print(f"  Real (Top 10): {target_denormalized.cpu().numpy()[:10]}")
                    print(f"---")

                        # Every 100 epochs: evaluate real-world performance
            if epoch % 10 == 0:
                real_metrics = self.real_scale_evaluation(self.model, val_loader, self.device)
                
                # Track real-world performance
                self.real_mae_list.append(real_metrics.get('mae_real', None))
                self.real_max_error_list.append(real_metrics.get('max_error_real', None))
                self.real_trans_mae_list.append(real_metrics.get('mae_trans_mm', None))
                self.real_rot_mae_list.append(real_metrics.get('mae_rot_deg', None))

            # Save checkpoint if improved
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"New best validation loss: {best_val_loss:.6f}")
                
                # Save "best" model
                best_model_path = model_path.replace(".pt", "_best.pt")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': self.train_losses,
                    'val_loss': self.val_losses,
                    'best_val_loss': best_val_loss,
                    'real_mae_list': self.real_mae_list,
                    'real_max_error_list': self.real_max_error_list,
                    'real_trans_mae_list': self.real_trans_mae_list,
                    'real_rot_mae_list': self.real_rot_mae_list,
                }, best_model_path)
                print(f"Best model saved to {best_model_path}")
            
            # Save periodic checkpoint
            if epoch % checkpoint_interval == 0 or epoch == n_epochs - 1:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': self.train_losses,
                    'val_loss': self.val_losses,
                    'real_mae_list': self.real_mae_list,
                    'real_max_error_list': self.real_max_error_list,
                    'real_trans_mae_list': self.real_trans_mae_list,
                    'real_rot_mae_list': self.real_rot_mae_list
                }, model_path)
                print(f"Checkpoint saved to {model_path}")
            
            # Early stopping if very good performance
            if val_loss < 1e-4:
                print(f"Validation loss {val_loss} is below threshold. Stopping training.")
                break
        
        return self.train_losses, self.val_losses
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load a model checkpoint.
        
        Args:
            checkpoint_path (str): Path to the checkpoint file
            
        Returns:
            int: The epoch to resume from
        """
        if not os.path.exists(checkpoint_path):
            print(f"Checkpoint {checkpoint_path} not found.")
            return 0
            
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state dict
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        # Load loss history
        if 'train_loss' in checkpoint:
            self.train_losses = checkpoint['train_loss']
            
        # Handle both old checkpoints with 'test_loss' and new ones with 'val_loss'
        if 'val_loss' in checkpoint:
            self.val_losses = checkpoint['val_loss']
        elif 'test_loss' in checkpoint:
            self.val_losses = checkpoint['test_loss']
        else:
            self.val_losses = []
            
        # Return the epoch to resume from
        return checkpoint.get('epoch', -1) + 1
        
    def save_checkpoint(self, model_path, epoch, is_best=False):
        """
        Save the model checkpoint.
        
        Args:
            model_path (str): Path to save the checkpoint
            epoch (int): Current epoch
            is_best (bool): Whether this is the best model so far
        """
        save_path = model_path
        if is_best:
            save_path = model_path.replace(".pt", "_best.pt")
            
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': self.train_losses,
            'val_loss': self.val_losses
        }
        
        if is_best:
            checkpoint['best_val_loss'] = self.val_losses[-1] if self.val_losses else float('inf')
            
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to {save_path}")
        
    def predict(self, X, device=None):
        """
        Make predictions using the trained model.
        
        Args:
            X (torch.Tensor or numpy.ndarray): Input data
            device (str, optional): Device to use for inference
            
        Returns:
            numpy.ndarray: Model predictions
        """
        # Use specified device or default to the trainer's device
        device = device or self.device
        
        # Convert input to tensor if it's a numpy array
        if isinstance(X, np.ndarray):
            X = torch.tensor(X, dtype=torch.float32)
            
        # Move input to device
        X = X.to(device)
        
        # Set model to evaluation mode
        self.model.eval()
        
        # Make predictions
        with torch.no_grad():
            predictions = self.model(X)
            
        # Convert predictions to numpy array
        return predictions.cpu().numpy() 