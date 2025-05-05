#!/usr/bin/env python3
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import torch.nn as nn
import argparse
import time
from datetime import datetime

from models import ModelWithResiduals, ModelWithFullyConnected
from trainer import Trainer
from utils.dataloader import get_dataloaders

DEFAULT_CONFIG = {
    "base_model_path": "./models/",
    # "base_dataset_path": "./datasets/",
    "base_dataset_path": "./",
    "datasets": {
        "patent": {
            "model_name": "patent_model",
            "base_dataset_path": "./",
            "data_file": "stacked_patent",
            "data_format": "npz"
        },
        "panasonic": {
            "model_name": "panasonic_model",
            "data_file": "stacked_panasonic",
            "base_dataset_path": "./",
            "data_format": "npz"
        }
    },
    "batch_size": 250,
    "learning_rate": 1e-5,
    "lr_gamma": 0.1,
    "lr_patience": 5,
    "checkpoint_interval": 10,
    "n_epochs": 1000,
    "random_seed": 42,
    "hidden_layer_size": 2048,
    "model_type": "residual",  # residual or fully_connected
    "num_blocks": 5,
    "dropout_rate": 0.000001,
    "max_samples": 1000000,
    "filter_nan_by": "ray_id"  #sample or 'ray_id' or 'sample_then_ray_id'
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["patent", "panasonic"], required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(DEFAULT_CONFIG["random_seed"])

    dataset_cfg = DEFAULT_CONFIG["datasets"][args.model_type]
    dataset_path = os.path.join(dataset_cfg["base_dataset_path"], dataset_cfg["data_file"])
    os.makedirs(DEFAULT_CONFIG["base_model_path"], exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{dataset_cfg['model_name']}_L1-loss_{timestamp}.pt"
    model_path = os.path.join(DEFAULT_CONFIG["base_model_path"], model_name)

    print(f"Training {args.model_type} model")
    print(f"Dataset: {dataset_path}")
    print(f"Model will be saved to: {model_path}")

    # Load data
    train_loader, val_loader = get_dataloaders(
        dataset_path,
        max_samples=DEFAULT_CONFIG["max_samples"],
        filter_nan_by=DEFAULT_CONFIG["filter_nan_by"],
        batch_size=DEFAULT_CONFIG["batch_size"],
        data_format=dataset_cfg['data_format'],
    )

    for X_batch, y_batch in train_loader:
        input_dim = X_batch.shape[1]
        output_dim = y_batch.shape[1]
        break
    print(f"Input dimension: {input_dim}")
    print(f"Output dimension: {output_dim}")
    if DEFAULT_CONFIG["model_type"] == "residual":
        model = ModelWithResiduals(
            input_dim,
            DEFAULT_CONFIG["hidden_layer_size"],
            output_dim,
            DEFAULT_CONFIG["num_blocks"]
        )
    else:
        model = ModelWithFullyConnected(
            input_dim,
            DEFAULT_CONFIG["hidden_layer_size"],
            output_dim,
            DEFAULT_CONFIG["num_blocks"],
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    trainer = Trainer(
        model,
        DEFAULT_CONFIG["learning_rate"],
        device,
        lr_scheduler_patience=DEFAULT_CONFIG["lr_patience"],
        lr_scheduler_factor=DEFAULT_CONFIG["lr_gamma"]
    )

    start_epoch = 0
    if args.resume:
        checkpoints = [
            os.path.join(DEFAULT_CONFIG["base_model_path"], f)
            for f in os.listdir(DEFAULT_CONFIG["base_model_path"])
            if f.startswith(dataset_cfg['model_name'])
        ]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=os.path.getmtime)
            print(f"Resuming from checkpoint: {latest_checkpoint}")
            start_epoch = trainer.load_checkpoint(latest_checkpoint)

    trainer.train(
        train_loader,
        val_loader,
        DEFAULT_CONFIG["n_epochs"],
        DEFAULT_CONFIG["checkpoint_interval"],
        model_path,
        start_epoch
    )

    # Final save
    torch.save({
        'epoch': DEFAULT_CONFIG["n_epochs"],
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'train_loss': trainer.train_losses,
        'val_loss': trainer.val_losses,
        'config': DEFAULT_CONFIG,
        'model_type': args.model_type,
        'timestamp': timestamp
    }, model_path)

    print(f"Final model saved to {model_path}")
    print(f"Best val loss: {min(trainer.val_losses):.6f} at epoch {trainer.val_losses.index(min(trainer.val_losses)) + 1}")

if __name__ == "__main__":
    main()
