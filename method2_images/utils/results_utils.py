import matplotlib.pyplot as plt
import torch
import numpy as np
import os

"""

Provides plotting utilities for model evaluation:
- plot_two_curves: plots train vs. validation loss curves over epochs
- plot_comp: compares true vs. predicted values across all output coordinates, saves scatter plots and numpy arrays

"""

def plot_losses(list1, list2, dirname, basefilename, units="Loss (MSE)", label1="train loss", label2="val loss"):
    """
    Plots two curves (e.g., train and validation loss) on the same graph and saves the figure.

    Parameters:
        list1 (list or array-like): Y-values for the first curve (e.g., training loss).
        list2 (list or array-like): Y-values for the second curve (e.g., validation loss).
        dirname (str): Directory name where the plot will be saved.
        basefilename (str): Filename for the saved plot image.
        units (str, optional): Label for the y-axis. Defaults to "Loss (MSE)".
        label1 (str, optional): Label for the first curve in the legend. Defaults to "train loss".
        label2 (str, optional): Label for the second curve in the legend. Defaults to "val loss".

    Side Effects:
        - Saves the plot as an image file in the specified directory.
        - Closes the figure after saving to free up memory.

    Raises:
        ValueError: If the input lists are not of the same length.

    Notes:
        - The x-axis represents the epoch index.
        - The plot includes a legend and axis labels.
    """
    if len(list1) != len(list2):
        raise ValueError("Both lists must be of the same length.")

    x = range(len(list1))  # Use indices as the x-axis

    plt.figure(figsize=(6, 6))
    plt.plot(x, list1, label=label1)
    plt.plot(x, list2, label=label2)
    plt.xlabel("Epoch",fontsize=18)
    plt.ylabel(units,fontsize=18)
    plt.legend(loc='upper right',bbox_to_anchor=(0.95,0.98),fontsize=14)
    #plt.grid(True)
    filename = os.path.join(os.getcwd(),dirname,basefilename)
    plt.savefig(filename)
    plt.close()  # Close the figure to free up memory


def plot_comp(labels,predictions,y_mean,y_std,results_dirs,ds_type,x):
    """
    Plots and saves scatter plots comparing true and predicted values for each output coordinate, after destrandardization.
    Parameters:
        labels (np.ndarray): Ground truth labels, assumed to be normalized and of shape (N, *output_shape).
        predictions (np.ndarray): Model predictions, assumed to be normalized and of shape (N, *output_shape).
        y_mean (np.ndarray): Mean used for normalization, of shape output_shape.
        y_std (np.ndarray): Standard deviation used for normalization, of shape output_shape.
        results_dirs (object): An object with attributes 'labels_and_preds' and 'plots' specifying directories for saving results.
        ds_type (str): Dataset type identifier (e.g., 'train', 'test').
        x (str or int): Additional identifier for the saved files.
    Side Effects:
        - Saves destrandardized labels and predictions as .npy files in results_dirs.labels_and_preds.
        - Generates and saves a grid of scatter plots (true vs. predicted) for each output coordinate in results_dirs.plots.
    Notes:
        - Assumes all inputs are numpy arrays on CPU.
        - Each subplot includes a trend line and is titled according to its coordinate.
        - Handles exceptions during plotting to avoid interruption.
    """
    # destrandardize labels and predictions
    y_mean_unsqueezed = np.expand_dims(y_mean,axis=0)
    y_std_unsqueezed = np.expand_dims(y_std,axis=0)
    labels, predictions = labels * y_std_unsqueezed + y_mean_unsqueezed, predictions * y_std_unsqueezed + y_mean_unsqueezed
    
    np.save(os.path.join(os.getcwd(),results_dirs.labels_and_preds,
                        f'{ds_type}_{x}_labels.npy'),labels)
    np.save(os.path.join(os.getcwd(),results_dirs.labels_and_preds,
                        f'{ds_type}_{x}_predictions.npy'),predictions)
            
    num_rows, num_cols = y_mean.shape
    title_func = lambda r,c: ["x","y"][int(c % 2)] + str(r) + ['_coord','_tilt'][c // 2]
    titles = [[title_func(r,c) for c in range(y_mean.shape[1])] for r in range(y_mean.shape[0])]
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(40,40)) # (40,20)
    for r in range(y_mean.shape[0]):
        for c in range(y_mean.shape[1]):
            try:
                coord_true = labels[:, r, c]
                coord_pred = predictions[:, r, c]
                ax = axes[r, c]
                ax.scatter(coord_true,coord_pred)
                coefs = np.polyfit(coord_true, coord_pred,1)
                trendline = np.poly1d(coefs)
                ax.plot(coord_true, trendline(coord_true), color='red', label='Trend Line')
                if r == 0 and c == 0:
                    ax.set_ylabel('predicted value',fontsize=14)
                ax.set_xlabel('actual value',fontsize=14)
                ax.set_title(titles[r][c],fontsize=16)
                ax.grid(True)
                ax.legend()
                ax.tick_params(axis='both',which='major',labelsize=12)
            except Exception as e:
                continue
    plt.subplots_adjust(wspace=0.6,hspace=0.6,top=0.95,bottom=0.05)
    plt.savefig(os.path.join(os.getcwd(),results_dirs.losses_plots,f'plot_coordinates_{ds_type}_{x}.png'))
    plt.close()
