import torch
from tqdm import tqdm
from utils import *
import os
"""

Defines the Trainer class for controlling model training and evaluation:
- Supports gradient accumulation
- Integrates both warmup and learning rate scheduling
- Evaluates model on train and test sets
- Handles checkpoint saving and evaluation plotting

"""


class Trainer:
    def __init__(self,dl_train,dl_test,train_size: int, test_size:int ,gradient_accumulation_steps: int,
                        device:str,model,train_criterion,eval_criterions,desc_eval_criterions:list[str],
                        optimizer,lr_scheduler,warmup_scheduler,use_ddp:bool, losses_plots_dir:str):
        self.dl_train = dl_train
        self.dl_test = dl_test
        self.train_size = train_size
        self.test_size = test_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.device = device
        self.model = model
        self.train_criterion = train_criterion
        self.eval_criterions = eval_criterions
        self.desc_eval_criterions = desc_eval_criterions
        assert len(self.eval_criterions) == len(self.desc_eval_criterions), f'Number of evaluation criterions ({len(eval_criterions)}) should be the same as the number of descriptions of such critertions ({len(desc_eval_criterions)})'
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.warmup_scheduler = warmup_scheduler
        self.train_losses = [[] for _ in eval_criterions]
        self.val_losses = [[] for _ in eval_criterions]
        self.lrs = []
        self.use_ddp = use_ddp
        self.losses_plots_dir = losses_plots_dir
        self.start_from_checkpoint = False

    def _get_dataloader_and_size(self,ds):
        if ds == 'test':
            dl = self.dl_test
            size = self.test_size
        else: # assume ds == 'train'
            dl = self.dl_train
            size = self.train_size
        return dl, size

    def _move_batch_to_device(self, images, metadata_list, labels):
        """
        Moves a batch of images, metadata, and labels to the specified device.

            images (list of torch.Tensor): List of image tensors to move.
            metadata_list (list of torch.Tensor): List of metadata tensors to move.
            labels (torch.Tensor): Tensor of labels to move.

            tuple:
                - new_images (list of torch.Tensor): Images moved to the target device.
                - new_metadata_list (list of torch.Tensor): Metadata moved to the target device.
                - labels (torch.Tensor): Labels moved to the target device.

            The returned lists and tensor are new objects on the target device; the original inputs are not modified.
        """
        new_images = []
        new_metadata_list = []
        for image, metadata in list(zip(images, metadata_list)):
            new_images.append(image.to(self.device, non_blocking=True))
            new_metadata_list.append(metadata.to(self.device, non_blocking=True))
        return new_images, new_metadata_list, labels.to(self.device, non_blocking=True)
    def _get_epoch(self):
        """
        Returns the number of epochs based on the recorded training losses.

        This method calculates the number of epochs by determining the length of the first element
        in the `train_losses` attribute. It asserts that there is at least one epoch recorded and
        that the number of training loss records matches the number of validation loss records.

        Returns:
            int: The number of epochs.

        Raises:
            AssertionError: If no epochs are recorded in `train_losses`.
            AssertionError: If the number of training and validation loss records do not match.
        """
        num_epochs = len(self.train_losses[0])
        assert num_epochs > 0, f'No epochs info'
        assert num_epochs == len(self.val_losses), f'Number of records for train losses (num_epochs) \
                                                                    and validation losses ({self.val_losses}) should be equal '
        return num_epochs - 1
    def _get_ten_interval_index_of_epoch(self):
        """
        Calculates the current ten-interval index based on the number of completed epochs.

        Returns:
            int: The index representing the current interval of ten epochs.

        Raises:
            AssertionError: If there are no epochs recorded in train_losses.
            AssertionError: If the number of train_losses and val_losses records do not match.

        Notes:
            - Assumes self.train_losses is a list of lists, where each sublist contains loss values per epoch.
            - Assumes self.val_losses is a list with validation loss values per epoch.
            - The returned index increases by 1 every 10 epochs (e.g., epochs 0-9 -> 0, 10-19 -> 1, etc.).
        """
        num_epochs = self._get_epoch()
        return (num_epochs - 1) // 10
    @clean_cuda_cache_and_gc
    def train_one_epoch(self):
        self.model.train()
        complete_optimization_step = False
        for batch_num, batch in enumerate(tqdm(self.dl_train, desc='train batches', unit='batch')):
            # unpack batch and move it to self.device
            images, metadata_list, labels = batch
            
            images, metadata_list, labels = self._move_batch_to_device(images, metadata_list, labels)
            
            if batch_num % self.gradient_accumulation_steps == 0:
                self.optimizer.zero_grad()
                complete_optimization_step = False
                        
            predictions = self.model([images, metadata_list])
            loss = self.train_criterion(predictions, labels) / self.gradient_accumulation_steps
            loss.backward()
            if (batch_num + 1) % self.gradient_accumulation_steps == 0:
                self.optimizer.step()
                complete_optimization_step = True
        if not complete_optimization_step:
            self.optimizer.step()
            complete_optimization_step = True
    @clean_cuda_cache_and_gc
    def eval_one_epoch(self,ds='test'):
        ds_losses = torch.zeros(len(self.eval_criterions),requires_grad=False)
        # validation
        self.model.eval()
        with torch.no_grad():
            dl, size = self._get_dataloader_and_size(ds)
            for batch_num, batch in enumerate(tqdm(dl, desc='test batches', unit='batch')):
                # unpack batch and move it to self.device
                images, metadata_list, labels = batch
            
                images, metadata_list, labels = self._move_batch_to_device(images, metadata_list, labels)
                # forward step
                predictions = self.model([images, metadata_list])
                p = labels.shape[0] / size
                for i, criterion in enumerate(self.eval_criterions):
                    loss = (criterion(predictions, labels) if i == 0 else criterion(predictions, labels, ds)) * p
                    # add to mean loss (appropriate to mean reduction for the loss)
                    ds_losses[i] += loss.item()
        if ds == 'test':
            for i, ds_loss in enumerate(ds_losses):
                self.val_losses[i].append(ds_loss.item())
        else:
            for i, ds_loss in enumerate(ds_losses):
                self.train_losses[i].append(ds_loss.item())
        return ds_losses
    
    def lr_scheduler_step(self,loss):
        # Record current learning rate
        if self.lr_scheduler is not None:
            # Both main LR scheduler and warmup dampening are active
            if self.warmup_scheduler is not None:
                # Apply warmup dampening temporarily during LR scheduler step
                with self.warmup_scheduler.dampening():
                    self.lr_scheduler.step(loss)
            else:
                # Only main LR scheduler is used
                self.lr_scheduler.step(loss)
        elif self.warmup_scheduler is not None:
            # No main LR scheduler; warmup scheduler controls LR directly
            self.warmup_scheduler.step()

    @clean_cuda_cache_and_gc
    def eval_one_epoch_predict(self,ds='test'): # 30.11.24: previously named eval_one_epoch_predict_batch, added lr scheduler step and losses history update
        ds_losses = torch.zeros(len(self.eval_criterions),requires_grad=False)
        # validation
        self.model.eval()
        all_labels = []
        all_predictions = []
        with torch.no_grad():
            dl, size = self._get_dataloader_and_size(ds)
            for batch_num,batch in enumerate(tqdm(dl, desc='test batches', unit='batch')):
                # unpack batch and move it to self.device
                images, metadata_list, labels = batch
            
                images, metadata_list, labels = self._move_batch_to_device(images, metadata_list, labels)
                # forward step
                predictions = self.model([images, metadata_list])
                p = labels.shape[0] / size
                for i, criterion in enumerate(self.eval_criterions):
                    loss = (criterion(predictions, labels) if i == 0 else criterion(predictions, labels, ds)) * p
                    # add to mean loss (appropriate to mean reduction for the loss)
                    ds_losses[i] += loss.item()
                all_labels.append(labels)
                all_predictions.append(predictions)
        labels_cat = torch.cat(all_labels)#.cpu().numpy()
        predictions_cat = torch.cat(all_predictions)#.cpu().numpy()
        if ds == 'test':
            for i, ds_loss in enumerate(ds_losses):
                self.val_losses[i].append(ds_loss.item())
        else:
            for i, ds_loss in enumerate(ds_losses):
                self.train_losses[i].append(ds_loss.item())
        return ds_losses, labels_cat, predictions_cat

    def plot_all_losses(self, plot_index):
        """
        Plots and saves the training and validation loss curves for all evaluation criteria.

        Args:
            plot_index (int): An index or identifier to distinguish the plot files.

        Iterates over all evaluation criteria described in `self.desc_eval_criterions`, and for each criterion,
        calls `plot_losses` to generate and save a plot of the corresponding training and validation losses.
        The plots are saved in `self.losses_plots_dir` with filenames formatted as 'losses_{title}_{plot_index}.png'.
        The y-axis label of each plot is set to 'Loss' with the appropriate units.
        """
        for i,(title, units) in enumerate(self.desc_eval_criterions):
            plot_losses(self.train_losses[i],self.val_losses[i],self.losses_plots_dir,f'losses_{title}_{plot_index}.png',f'Loss ({units})')

    def process_epoch(self, rank, train_sampler, test_sampler, epoch, checkpointer,
                        y_stats, main_device, world_size, results_dirs, dataset_setup, use_ddp):
        if use_ddp:
            train_sampler.set_epoch(epoch)
            test_sampler.set_epoch(epoch)
        if epoch != 0:
            # update schedulers (lr and warmup)
            self.lr_scheduler_step(self.val_losses[0][-1])
            # train epoch
            self.train_one_epoch()
            if use_ddp:
                dist.barrier()
        plot_index = epoch // 10
        plot_epoch = (epoch % 10 == 0)
        if plot_epoch:
            # eval train ds
            train_losses, local_train_labels, local_train_predictions = self.eval_one_epoch_predict(ds='train')
            if use_ddp:
                train_losses_tensor, train_labels, train_predictions = aggregate_and_gather_metrics_with_labels_and_preds(
                    train_losses, local_train_labels, local_train_predictions, main_device, world_size
                )
                for i, loss in enumerate(train_losses):
                    self.train_losses[i][-1] = loss
            else:
                train_labels, train_predictions = local_train_labels, local_train_predictions
            # eval test ds
            val_losses, local_test_labels, local_test_predictions = self.eval_one_epoch_predict()
            if use_ddp:
                val_losses_tensor, test_labels, test_predictions = aggregate_and_gather_metrics_with_labels_and_preds(
                    val_losses, local_test_labels, local_test_predictions, main_device, world_size
                )
                for i, loss in enumerate(val_losses):
                    self.val_losses[i][-1] = loss
            else:
                test_labels, test_predictions = local_test_labels, local_test_predictions

            for ds_type in ['train','test']:
                if (rank == (1 % world_size) and ds_type == 'train') or (rank == (2 % world_size) and ds_type == 'test'):
                    if ds_type=='train':
                        labels, predictions = train_labels, train_predictions
                    else:
                        labels, predictions = test_labels, test_predictions
                    # convert labels and predictions to np.ndarray for usage in plot_comp
                    labels, predictions = labels.cpu().numpy(), predictions.cpu().numpy()
                    y_mean, y_std = y_stats[ds_type]['mean'], y_stats[ds_type]['std']
                    # prepare plotter and plot comparisons between labels and predictions
                    plot_comp(labels,predictions,y_mean,y_std,results_dirs,ds_type,plot_index)
            if use_ddp:
                # make sure all processes wait for the processes which plot the comparisons between labels and predictions        
                dist.barrier()
        else:
            train_losses = self.eval_one_epoch(ds='train')
            
            if use_ddp:
                train_losses =  aggregate_and_gather_metrics(train_losses,main_device)
                for i, loss in enumerate(train_losses):
                    self.train_losses[i][-1] = loss
            
            val_losses = self.eval_one_epoch()
            
            if use_ddp:
                val_losses = aggregate_and_gather_metrics(val_losses,main_device)
                for i, loss in enumerate(val_losses):
                    self.val_losses[i][-1] = loss
        
        # record latest lr
        self.lrs.append(self.optimizer.param_groups[0]['lr'])

        if rank == 0:
            checkpointer.save_checkpoint(epoch, plot_index)
            for i,(title,units) in enumerate(self.desc_eval_criterions):
                print(f"Epoch {epoch}: Train {title} Loss: {train_losses[i]:.4f}, Val {title} Loss: {val_losses[i]:.4f}")
            self.plot_all_losses(plot_index)
        if use_ddp:
            dist.barrier()