import torch
from tqdm import tqdm
from utils import *
import os
import torch.distributed as dist
"""

Defines the Trainer class for controlling model training and evaluation:
- Supports gradient accumulation
- Integrates learning rate scheduling
- Evaluates model on train and test sets
- Handles checkpoint saving and evaluation plotting

"""


class Trainer:
    def __init__(self,dl_train,dl_test,train_size: int, test_size:int ,gradient_accumulation_steps: int,
                        device:str,model,train_criterion,eval_criterions,desc_eval_criterions:list[str],
                        optimizer,lr_scheduler,use_ddp:bool, losses_plots_dir:str):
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
        self.train_losses = [[] for _ in eval_criterions]
        self.val_losses = [[] for _ in eval_criterions]
        self.lrs = []
        self.use_ddp = use_ddp
        self.losses_plots_dir = losses_plots_dir
        self.start_from_checkpoint = False
        self.device_type = 'cuda' if isinstance(self.device,int) else 'cpu'
        self.scaler = torch.amp.GradScaler(self.device_type)
        self.starting_epoch = 0
        #self.min_val = 1e2
    def _get_dataloader_and_size(self,ds):
        if ds == 'test':
            dl = self.dl_test
            size = self.test_size
        else: # assume ds == 'train'
            dl = self.dl_train
            size = self.train_size
        return dl, size

    def _move_batch_to_device(self, images, labels):
        """
        Moves a batch of images, and labels to the specified device.

            images (list of torch.Tensor): List of image tensors to move.
            labels (torch.Tensor): Tensor of labels to move.

            tuple:
                - new_images (list of torch.Tensor): Images moved to the target device.
                - labels (torch.Tensor): Labels moved to the target device.

            The returned lists and tensor are new objects on the target device; the original inputs are not modified.
        """
        new_images = []
        for image in images:
            new_images.append(image.to(self.device, non_blocking=True))
        return new_images, labels.to(self.device, non_blocking=True)
    @clean_cuda_cache_and_gc
    def train_one_epoch(self):
        self.model.train()
        complete_optimization_step = False
        for batch_num, batch in enumerate(tqdm(self.dl_train, desc='train batches', unit='batch')):
            # unpack batch and move it to self.device
            images, labels = batch
            
            images, labels = self._move_batch_to_device(images, labels)
            
            if batch_num % self.gradient_accumulation_steps == 0:
                self.optimizer.zero_grad()
                complete_optimization_step = False
            
            with torch.autocast(device_type=self.device_type,dtype=torch.bfloat16):
                predictions = self.model(images)
                loss = self.train_criterion(predictions, labels) / self.gradient_accumulation_steps
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            if (batch_num + 1) % self.gradient_accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                complete_optimization_step = True
        if not complete_optimization_step:
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
    @clean_cuda_cache_and_gc
    def eval_one_epoch(self,ds='test'):
        ds_losses = torch.zeros(len(self.eval_criterions),requires_grad=False)
        # validation
        self.model.eval()
        with torch.no_grad():
            dl, size = self._get_dataloader_and_size(ds)
            for batch_num, batch in enumerate(tqdm(dl, desc='test batches', unit='batch')):
                # unpack batch and move it to self.device
                images, labels = batch
            
                images, labels = self._move_batch_to_device(images, labels)
                # forward step
                with torch.autocast(device_type=self.device_type,dtype=torch.bfloat16):
                    predictions = self.model(images)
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
        if self.lr_scheduler is not None:
            self.lr_scheduler.step(loss)

    @clean_cuda_cache_and_gc
    def eval_one_epoch_predict(self,ds='test'):
        ds_losses = torch.zeros(len(self.eval_criterions),requires_grad=False)
        # validation
        self.model.eval()
        all_labels = []
        all_predictions = []
        with torch.no_grad():
            dl, size = self._get_dataloader_and_size(ds)
            for batch_num,batch in enumerate(tqdm(dl, desc='test batches', unit='batch')):
                # unpack batch and move it to self.device
                images, labels = batch
            
                images, labels = self._move_batch_to_device(images, labels)
                # forward step
                with torch.autocast(device_type=self.device_type,dtype=torch.bfloat16):
                    predictions = self.model(images)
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
        epoch += self.starting_epoch
        if use_ddp:
            train_sampler.set_epoch(epoch)
            test_sampler.set_epoch(epoch)
        if epoch != 0:
            # update lr schedulers
            self.lr_scheduler_step(self.train_losses[0][-1])
            # train epoch
            self.train_one_epoch()
            if use_ddp:
                dist.barrier()
        # Notes:
        # 1. For deeper understanding of the learning progress without exploiting too much storage memory and time overhead,
        #    we store additional results (scatter plots with tendency line, predictions and ground truths for each dataset) each 10 epochs
        # 2. For each period section of 10 epochs we store the last executed checkpoint, not only for the reasons mentioned in section 1,
        #    but also for being able to continue the run of the model (with or without ddp) from a desired ending of a 10 epochs period section
        plot_index = epoch // 10
        plot_epoch = (epoch % 10 == 0)
        if plot_epoch:
            # eval train ds
            train_losses, local_train_labels, local_train_predictions = self.eval_one_epoch_predict(ds='train')
            if use_ddp:
                train_losses, train_labels, train_predictions = aggregate_and_gather_metrics_with_labels_and_preds(
                    train_losses, local_train_labels, local_train_predictions, main_device, world_size
                )
                for i, loss in enumerate(train_losses):
                    self.train_losses[i][-1] = loss
            else:
                train_labels, train_predictions = local_train_labels.cpu().numpy(), local_train_predictions.to(torch.float32).cpu().numpy()
            # eval test ds
            val_losses, local_test_labels, local_test_predictions = self.eval_one_epoch_predict()
            if use_ddp:
                val_losses, test_labels, test_predictions = aggregate_and_gather_metrics_with_labels_and_preds(
                    val_losses, local_test_labels, local_test_predictions, main_device, world_size
                )
                for i, loss in enumerate(val_losses):
                    self.val_losses[i][-1] = loss
            else:
                test_labels, test_predictions = local_test_labels.cpu().numpy(), local_test_predictions.to(torch.float32).cpu().numpy()
            for ds_type in ['train','test']:
                if world_size == 0 or (rank == (1 % world_size) and ds_type == 'train') or (rank == (2 % world_size) and ds_type == 'test'):
                    if ds_type=='train':
                        labels, predictions = train_labels, train_predictions
                    else:
                        labels, predictions = test_labels, test_predictions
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
            #if self.min_val > val_losses[0][-1]:
                #self.min_val = val_losses[0][-1]
                #checkpointer.save_checkpoint(epoch, 'min_val')
            for i,(title,units) in enumerate(self.desc_eval_criterions):
                print(f"Epoch {epoch}: Train {title} Loss: {train_losses[i]:.4f}, Val {title} Loss: {val_losses[i]:.4f}")
            self.plot_all_losses(plot_index)
        if use_ddp:
            dist.barrier()
