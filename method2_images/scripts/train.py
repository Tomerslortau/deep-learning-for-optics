# ===== START: IMPORT MODULES ===
import argparse
import json
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_warmup import UntunedLinearWarmup
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sys import path
from tqdm import tqdm
import os
import gc
from datasets import *
from models import *
from training import *
from utils import *
# =====   END: IMPORT MODULES ===

# ===== START:    DDP UTILS   ===
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
# =====   END:    DDP UTILS   ===

"""

Main training script for running single-GPU or multi-GPU DDP experiments:
- Loads dataset and statistics
- Initializes model, optimizer, schedulers, dataloaders
- Trains model across multiple epochs
- Saves checkpoints and evaluation plots

"""

def init_stats(ds_type, dl_gen):
    """Initialize statistics for the dataset and save them in the stats_dir directory."""
    ds = ImagesFaultsDataset(setup.dataset,ds_type=ds_type)
    dl = dl_gen.generate(ds,True,None)
    stats = Stats(ds, dl)
    stats.init_stats()
    stats.export_stats()
    del stats
    del dl
    del ds
    gc.collect()

def init_optimizer(model,model_setup):
    if model_setup.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=model_setup.lr)
    elif model_setup.optimizer == 'AdamW':
        # AdamW optimizer with weight decay
        # AdamW is a variant of Adam that decouples weight decay from the optimization step.
        # It is often used in deep learning to improve generalization and prevent overfitting.
        optimizer = torch.optim.AdamW(model.parameters(), lr=model_setup.lr,weight_decay=model_setup.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {model_setup.optimizer}")
    return optimizer

def load_datasets(dataset_setup):
    ds_train = ImagesFaultsDataset(dataset_setup,ds_type='train')
    ds_test = ImagesFaultsDataset(dataset_setup,ds_type='test')
    # init stats
    stats = Stats(ds_train,None)
    # load stats for ds_train
    stats.init_stats() # assuming stats have been calculated
    # assign to ds_test the stats of ds_train
    stats.ds = ds_test
    stats.set_stats(ds_train.X_mean,ds_train.X_std,ds_train.y_mean,ds_train.y_std)
    del stats

    return ds_train, ds_test

def init_model(ds_train,devices, use_ddp):
    resolution = [ds_train.f_images[ds_name].shape[2:] for ds_name in ds_train.images_ds_names] 
    model = MultiResNet18_MLP(ds_train.num_images, ds_train.metadata_size, ds_train.labels_shape, devices)
    if use_ddp:
        model = DDP(model) # Note: device_ids and output_ids are None in order to allow the devices managment to occur from the model side
    return model

def init_scheduler(optimizer,model_setup):
    if model_setup.lr_scheduler_decay is not None:
        lr_scheduler = ReduceLROnPlateau(optimizer,'min',patience=10,factor=model_setup.lr_scheduler_decay)
    else:
        lr_scheduler = None
    return lr_scheduler

def init_warmup_scheduler(optimizer,model_setup):
    if model_setup.use_warmup:
        warmup_scheduler = UntunedLinearWarmup(optimizer)
        # The UntunedLinearWarmup scales the effective learning rate by t / 2000 at each epoch,
        # where t is the current epoch number. This dampens the learning rate early in training.
        # Since num_epochs << 2000 (e.g., 260 < 2000), the factor remains < 1,
        # gradually increasing toward the target learning rate.
        # This is designed for use with AdamW (beta2 = 0.999) and complements
        # the main validation loss-based learning rate scheduler.
    else:
        warmup_scheduler = None
    return warmup_scheduler

def init_dataloaders(rank, dl_gen, ds_train, ds_test, world_size, use_ddp):
    if use_ddp:
        # Use DistributedSampler for distributed training
        train_sampler = DistributedSampler(ds_train, num_replicas=world_size, rank=rank)
        test_sampler = DistributedSampler(ds_test, num_replicas=world_size, rank=rank)
    else:
        # Use default sampler for non-distributed training
        train_sampler = None
        test_sampler = None
    # Generate DataLoaders for training and testing datasets
    dl_train = dl_gen.generate(ds_train, False, sampler=train_sampler)
    dl_test = dl_gen.generate(ds_test, False, sampler=test_sampler)
    
    return dl_train, dl_test, train_sampler, test_sampler

def run_training_process(rank: int,world_size: int ,dataset_setup,model_setup,torch_setup,results_dirs,dl_gen,use_ddp:bool = True):
    if use_ddp:
        main_device, devices = init_distributed_mode(rank,world_size,torch_setup)
    elif len(torch_setup.devices) == 0:
        main_device = 'cpu'
        devices = [main_device]
    else:
        main_device = torch_setup.devices[0][0].index
        devices = [main_device]
    ds_train, ds_test = load_datasets(dataset_setup)
    y_stats = {'train':{'mean':ds_train.y_mean.numpy().copy(),'std':ds_train.y_std.numpy().copy()},
                'test':{ 'mean':ds_test.y_mean.numpy().copy(), 'std':ds_test.y_std.numpy().copy()}} # .copy() added for protection from unintended mutations
    model = init_model(ds_train,devices, use_ddp)
    optimizer = init_optimizer(model,model_setup)
    num_epochs = 1 if model_setup.mode == 'eval' else model_setup.num_epochs
    train_criterion = nn.MSELoss()
    eval_criterions = [nn.MSELoss(),NonStandardizedSubsetL1Loss([0,1],y_stats,main_device),NonStandardizedSubsetL1Loss([2,3],y_stats,main_device)]
    desc_eval_criterions = [
        ('standardized-MSE', 'MSE'),
        ('non-standardized-MAE translational [mm]', 'MAE [mm]'),
        ('non-standardized-MAE rotational [deg]', 'MAE [deg]')
    ]

    lr_scheduler = init_scheduler(optimizer,model_setup)
    warmup_scheduler = init_warmup_scheduler(optimizer,model_setup)

    train_size = len(ds_train)
    test_size = len(ds_test)

    dl_train, dl_test, train_sampler, test_sampler = init_dataloaders(rank, dl_gen, ds_train, ds_test, world_size, use_ddp)
    trainer = Trainer(dl_train,dl_test,train_size,test_size,model_setup.gradient_accumulation_steps,
                            main_device,model,train_criterion,eval_criterions,desc_eval_criterions,optimizer,
                            lr_scheduler,warmup_scheduler,use_ddp,results_dirs.losses_plots)

    checkpointer = CheckpointHandler(dataset_setup, model_setup, results_dirs.checkpoints, trainer)
    
    for epoch in tqdm(range(num_epochs), desc=model_setup.mode, unit='epoch'):
        trainer.process_epoch(rank, train_sampler, test_sampler, epoch, checkpointer,
                    y_stats, main_device, world_size, results_dirs, dataset_setup, use_ddp)
    cleanup()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train / evaluate an images and faults dataset according to requested setup json file")
    
    parser.add_argument('--setup', type=str, required=True,help='Input setup json file')
    
    args = parser.parse_args()
    
    setup_json_filename = args.setup
    
    assert setup_json_filename.endswith('.json'), 'Please provide a JSON setup file'

    with open(setup_json_filename,'r') as f:
        input_setup_dict = json.load(f)

    setup = create_setup_object(input_setup_dict)
    torch_setup = setup.torch
    dataset_setup = setup.dataset
    # Modify devices in torch_setup.devices from cuda_num to torch.device(cuda:cuda_num) if torch.cuda.is_available()
    #                                                                                       (otherwise to cpu)
    torch_setup.devices = [[torch.device(f'cuda:{cuda_num}' if torch.cuda.is_available() else 'cpu')
                                for cuda_num in cuda_nums]
                                for cuda_nums in torch_setup.devices]
    world_size = len(torch_setup.devices)

    images_file = setup.dataset.images_file
    labels_file = setup.dataset.labels_file

    override_all_next = False
    for dirpath in [setup.results.losses_plots, setup.results.labels_and_preds,
                    setup.results.checkpoints, setup.dataset.stats_dir]:
        full_dirpath = os.path.join(os.getcwd(),dirpath)
        if not os.path.exists(full_dirpath):
            print(f'creating directory: {dirpath}')
            os.makedirs(dirpath,exist_ok=True)
        # save setup json file in the comp folder location as setup.json
        setup_json_file_dest_path = os.path.join(full_dirpath,'setup.json')
        if os.path.exists(setup_json_file_dest_path):
            if override_all_next:
                with open(setup_json_file_dest_path,'w') as f:
                    json.dump(input_setup_dict,f)
            ans = input(f'{dirpath} already exists. Do you wish to override it? (Y/A/[N])')
            if ans == 'Y' or ans == 'A':
                with open(setup_json_file_dest_path,'w') as f:
                    json.dump(input_setup_dict,f)
                if ans == 'A':
                    override_all_next = True
            else:
                quit()

    dl_gen = ImagesFaultsDataLoaderGenerator(setup.dataloader,world_size)
    
    # Initialize statistics for each dataset and save them in the stats_dir directory.
    for ds_type in ['train','test']:
        init_stats(ds_type,dl_gen)
    

    if len(torch_setup.devices) <= 1:
        run_training_process(0,1,dataset_setup,setup.model,torch_setup,setup.results,dl_gen,use_ddp=False)
    else:
        mp.spawn(run_training_process,args=(world_size,dataset_setup,setup.model,torch_setup,setup.results,dl_gen),nprocs=world_size,join=True)

