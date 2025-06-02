import torch.distributed as dist
import torch
import os
"""

Provides utilities for setting up and cleaning up PyTorch Distributed Data Parallel (DDP) training.
Also includes functions to aggregate metrics and model predictions across multiple processes.

"""

def init_distributed_mode(rank, world_size, torch_setup):
    """
    Initializes the distributed mode for a multi-GPU setup.

    This function sets up the environment for distributed training by determining
    the devices to be used for the given rank, configuring the main device, and 
    preparing the process for distributed computation.

    Args:
        rank (int): The rank of the current process in the distributed setup.
        world_size (int): The total number of processes participating in the distributed setup.
        torch_setup (object): An object containing the device configuration, where 
            `torch_setup.devices` is a nested list of device indices for each rank.

    Returns:
        tuple: A tuple containing:
            - main_device (int): The index of the main device for the current rank.
            - devices (list of int): A list of device indices assigned to the current rank.
    """
    devices_flat = [dev.index for devs in torch_setup.devices for dev in devs]
    rank_main_device = torch_setup.devices[rank][0].index
    main_device = devices_flat.index(rank_main_device)
    str_devices = ','.join(map(str, devices_flat))
    process_setup(rank, world_size, str_devices, main_device, torch_setup)
    devices = list(range(main_device,main_device+len(torch_setup.devices[rank])))
    return main_device, devices


def process_setup(rank, world_size,str_devices, main_device_num,torch_setup):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(torch_setup.port)
    os.environ['CUDA_VISIBLE_DEVICES'] = str_devices
    # initialize the process group
    dist.init_process_group("nccl",rank=rank,world_size=world_size)
    print(f'{rank}->{main_device_num}')
    torch.cuda.set_device(main_device_num)
    if torch_setup.seed is not None:
        # if consistent and deterministic results are demanded for all devices
        torch.manual_seed(torch_setup.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

def aggregate_and_gather_metrics(losses, main_device):
    metrics = []
    for loss in losses:
        if isinstance(loss, torch.Tensor):
            loss_tensor = loss.to(main_device)
        else:
            loss_tensor = torch.tensor(loss,device=main_device,requires_grad=False)
        dist.barrier()
        dist.all_reduce(loss_tensor,op=dist.ReduceOp.SUM)
        metrics.append(loss_tensor.item())
    return metrics

def aggregate_and_gather_metrics_with_labels_and_preds(local_losses, local_labels, local_predictions, main_device, world_size):
    losses = aggregate_and_gather_metrics(local_losses, main_device)
    gathered_labels = [torch.zeros_like(local_labels) for _ in range(world_size)]
    gathered_predictions = [torch.zeros_like(local_predictions) for _ in range(world_size)]
    dist.barrier()
    dist.all_gather(gathered_labels, local_labels)
    dist.all_gather(gathered_predictions, local_predictions)

    labels = torch.cat(gathered_labels).cpu().numpy()
    predictions = torch.cat(gathered_predictions).cpu().numpy()

    return losses, labels, predictions
