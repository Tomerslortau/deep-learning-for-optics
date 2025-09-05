import os
import torch
"""

Handles checkpoint saving and loading for models and optimizers.
Includes utilities to handle both single-device and DistributedDataParallel (DDP) checkpoints.

"""

class CheckpointHandler:
    def __init__(self, dataset_setup, model_setup, checkpoints_dir, trainer):
        self.checkpoint_filename_func = lambda x: os.path.join(os.getcwd(),checkpoints_dir,f'{x}.pt')
        self.checkpoint_path = model_setup.init_checkpoint
        self.trainer = trainer
        if self.checkpoint_path is not None:
            assert os.path.exists(self.checkpoint_path), f"Checkpoint file {self.checkpoint_path} does not exist."
            self.load_checkpoint()
            self.trainer.start_from_checkpoint = True
        self.images_file = dataset_setup.images_file
        self.labels_file = dataset_setup.labels_file
    def load_checkpoint(self):
        """
        Load model and optimizer states from a checkpoint file to self.trainer.

        This function assumes the checkpoint file contains both the model's state dictionary
        and the optimizer's state dictionary. It also handles the case where the model's state
        dictionary keys are prefixed with 'module.' (e.g., when using DistributedDataParallel).
        """
        with torch.no_grad():
            # Load the model state dictionary from the checkpoint file
            checkpoint = torch.load(self.checkpoint_path, weights_only=False, map_location=f'cuda:{self.trainer.device}' if self.trainer.device is not None else 'cpu')
            model_state_dict = checkpoint['model_state_dict']
            
            # Load use_ddp flag from the checkpoint file
            use_ddp = checkpoint['use_ddp']
            if use_ddp and not self.trainer.use_ddp:
                # If the model was saved using DistributedDataParallel, remove the 'module.' prefix from keys
                model_state_dict = {key[len('module.'):]: val for (key, val) in model_state_dict.items()}
            elif not use_ddp and self.trainer.use_ddp:
                # If the model was saved without DistributedDataParallel, add the 'module.' prefix to keys
                model_state_dict = {f'module.{key}': val for (key, val) in model_state_dict.items()}
            # Otherwise, ddp checkpointed usage is the same as the currently expected one
            # So the initial model_state_dict can remain unchanged
            
            # Load the state dictionary into the model
            self.trainer.model.load_state_dict(model_state_dict)
            del model_state_dict  # Free memory

            epoch = checkpoint['epoch']
            # starting epoch
            self.trainer.starting_epoch = epoch + 1
            self.trainer.train_losses = checkpoint["train_losses"]
            self.trainer.val_losses = checkpoint["val_losses"]
            # Load the optimizer state dictionary from the checkpoint file
            optimizer_state_dict = checkpoint['optimizer_state_dict']
            self.trainer.optimizer.load_state_dict(optimizer_state_dict)
            del optimizer_state_dict  # Free memory
            # Load the state dictionary into the lr scheduler if such exists
            if self.trainer.lr_scheduler is not None:
                lr_scheduler_state_dict = checkpoint['lr_scheduler_state_dict']
                self.trainer.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
                del lr_scheduler_state_dict
            
            
            
    def _get_filename(self, plot_index)->str:
        return self.checkpoint_filename_func(plot_index)


    def save_checkpoint(self, epoch, plot_index):
        assert self.trainer is not None
        checkpoint = {
            'model_state_dict': self.trainer.model.state_dict(),
            'optimizer_state_dict': self.trainer.optimizer.state_dict(),
            'lr_scheduler_state_dict': self.trainer.lr_scheduler.state_dict() if self.trainer.lr_scheduler is not None else None,
            'train_criterion': self.trainer.train_criterion,
            'eval_criterions': self.trainer.eval_criterions,
            'train_losses': self.trainer.train_losses,
            'val_losses': self.trainer.val_losses,
            'lrs': self.trainer.lrs,
            'epoch': epoch,
            'use_ddp': self.trainer.use_ddp,
            'dataset_images_file':self.images_file,
            'dataset_labels_file':self.labels_file
            }
        filename = self._get_filename(plot_index)
        torch.save(checkpoint, filename)
