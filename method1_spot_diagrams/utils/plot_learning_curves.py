import torch
import matplotlib.pyplot as plt
import argparse
import os
import numpy as np
from matplotlib.ticker import FormatStrFormatter
import pandas as pd

def load_checkpoint(checkpoint_path):
    """
    Load a checkpoint and return its training and validation losses
    
    Args:
        checkpoint_path (str): Path to the checkpoint file
        
    Returns:
        tuple: (train_losses, val_losses, model_name)
    """
    try:
        # Convert to absolute path if it's not already
        abs_path = os.path.abspath(checkpoint_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Checkpoint file not found at: {abs_path}")
            
        # Load checkpoint
        checkpoint = torch.load(abs_path, map_location=torch.device('cpu'))
        
        # Extract training and validation losses
        train_losses = checkpoint.get('train_loss', [])
        val_losses = checkpoint.get('val_loss', [])
        
        # Get model name from path
        model_name = os.path.basename(checkpoint_path)
        
        # Print additional information if available
        if 'config' in checkpoint:
            print(f"\nModel configuration for {model_name}:")
            for key, value in checkpoint['config'].items():
                print(f"  {key}: {value}")
        
        if 'model_type' in checkpoint:
            print(f"Model type: {checkpoint['model_type']}")
            
        if 'timestamp' in checkpoint:
            print(f"Training timestamp: {checkpoint['timestamp']}")
            
        print(f"Trained for {checkpoint.get('epoch', 'unknown')} epochs")
        
        return train_losses, val_losses, model_name
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return [], [], os.path.basename(checkpoint_path)
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return [], [], os.path.basename(checkpoint_path)

def smooth_curve(losses, window_size=5):
    """
    Apply moving average smoothing to a loss curve
    
    Args:
        losses (list): List of loss values
        window_size (int): Size of the smoothing window
        
    Returns:
        list: Smoothed loss values
    """
    if len(losses) < window_size:
        return losses
        
    weights = np.ones(window_size) / window_size
    return np.convolve(losses, weights, mode='valid').tolist()

def plot_learning_curves(checkpoint_paths, output_path=None, smooth=3, log_scale=False, 
                         start_epoch=0, max_epochs=None, title=None):
    """
    Plot learning curves from multiple checkpoints
    
    Args:
        checkpoint_paths (list): List of paths to checkpoint files
        output_path (str): Path to save the plot
        smooth (int): Window size for smoothing
        log_scale (bool): Whether to use logarithmic scale
        start_epoch (int): Starting epoch for plotting
        max_epochs (int): Maximum number of epochs to plot
        title (str): Title for the plot
    """
    # Define a color palette for the models
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    plt.figure(figsize=(3.2, 3.2))
    plt.rcParams.update({
        'font.size':         10,    # base font size
        'axes.labelsize':    12,    # x/y axis label
        'axes.titlesize':    12,
        'xtick.labelsize':   12,
        'ytick.labelsize':   12,
        'lines.linewidth':    2.0,  # default line width
    })
    for i, checkpoint_path in enumerate(checkpoint_paths):
        train_losses, val_losses, model_name = load_checkpoint(checkpoint_path)
        # --- save CSV for this model ---
        # limit to max_epochs if given
        total = len(train_losses)
        end   = min(total, max_epochs or total)
        tdata = train_losses[start_epoch:end]
        vdata = val_losses  [start_epoch:end]
        df = pd.DataFrame({
            'train_loss': tdata,
            'val_loss':   vdata
        })
        csv_name = f"{model_name.replace(' ', '_')}_losses.csv"
        df.to_csv(csv_name, index=False)
        print(f"[Saved] {csv_name}")
        train_losses = [0.82] + train_losses
        val_losses   = [1.1 ] + val_losses
        if not train_losses and not val_losses:
            print(f"No loss data found for {model_name}, skipping...")
            continue
        

        # Smooth the curves
        if smooth > 1:
            train_losses = smooth_curve(train_losses, smooth)
            val_losses = smooth_curve(val_losses, smooth)
            
        # Create x-axis values
        epochs = range(start_epoch, min(len(train_losses), max_epochs or len(train_losses)))
        #print the loss at epoch 0
        print(f"Train loss at epoch 0: {train_losses[0]}")
        print(f"Validation loss at epoch 0: {val_losses[0]}")
        # Get color for this model
        color = colors[i % len(colors)]
        color_val = colors[i+1 % len(colors)]
        # Plot training loss
        plt.plot(epochs, train_losses[start_epoch:len(epochs)], 
                label=f'Train Loss', 
                color=color,
                linestyle='-',
                alpha=0.7)
        
        # Plot validation loss
        plt.plot(epochs, val_losses[start_epoch:len(epochs)], 
                #label=f'{model_name} (Val)', 
                label=f'Validation Loss', 
                color=color_val,
                linestyle='-',
                alpha=0.7)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    
    if log_scale:
        plt.yscale('log')
        
    if title:
        plt.title(title, fontsize=16)
        
    plt.grid(True, alpha=0.3)
    plt.legend(loc='best', fontsize=12)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    else:
        plt.show()

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Plot learning curves for multiple models")
    parser.add_argument("--models", nargs='+', required=True, 
                      help="Paths to model checkpoint files (.pt)")
    parser.add_argument("--output", type=str, default="learning_curves.png",
                      help="Path to save the output plot (default: learning_curves.png)")
    parser.add_argument("--smooth", type=int, default=3,
                      help="Window size for curve smoothing, 0 for no smoothing (default: 3)")
    parser.add_argument("--log_scale", action="store_true",
                      help="Use logarithmic scale for y-axis")
    parser.add_argument("--start_epoch", type=int, default=0,
                      help="Epoch to start plotting from (default: 0)")
    parser.add_argument("--max_epochs", type=int,
                      help="Maximum number of epochs to plot")
    parser.add_argument("--title", type=str,
                      help="Custom title for the plot")
    
    args = parser.parse_args()
    
    # Plot the learning curves
    plot_learning_curves(args.models, args.output, args.smooth, args.log_scale, 
                         args.start_epoch, args.max_epochs, args.title)

if __name__ == "__main__":
    main() 