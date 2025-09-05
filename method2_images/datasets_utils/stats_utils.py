import torch
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

"""

Module to calculate, load, and export datasets statistics:
- Computes means and standard deviations for images and labels
- Stores statistics to disk for reuse
- Includes plotting and JSON export for analysis
Used for dataset normalization during model training.

NOTE: The module assumes the images datasets file contains dataset for each images dataset i of shape (N_samples, 1, Hi, Wi)

"""



class Stats:
    def __init__(self,ds,dl):
        self.ds = ds
        self.dl = dl
        self.stats_dir = ds.stats_dir

    def calculate_stats(self):
        with torch.no_grad():
            images_shapes = [self.ds.f_images[ds_name].shape[1:] for ds_name in self.ds.images_ds_names]
            y_shape = self.ds.labels_shape # self.ds.f_labels['labels'].shape[1:]
            X_mean = [torch.zeros(img_shape) for img_shape in images_shapes]
            X2_mean = [torch.zeros(img_shape) for img_shape in images_shapes]
            X_std = [torch.zeros(img_shape) for img_shape in images_shapes]
            y_mean = torch.zeros(y_shape)
            y2_mean = torch.zeros(y_shape)
            y_std = torch.zeros(y_shape)
            # caculate X_mean, X_std, y_mean, y_std
            size = len(self.ds)
            sqrt_size = np.sqrt(size)
            for batch_num,(images, labels) in enumerate(tqdm(self.dl, desc='calc X_mean, y_mean', unit='batch')):
                p = labels.shape[0] / size
                # calc y_mean, y2_mean
                y_mean += p * labels.mean(dim=0)
                y2_mean += torch.norm(labels / sqrt_size,dim=0)**2
                
                # calc X_mean, X2_mean
                for i in range(self.ds.num_images):
                    curr_images = images[i]
                    X_mean[i] += p * curr_images.mean(dim=0)
                    X2_mean[i] += torch.norm(curr_images / sqrt_size,dim=0)**2
                
            for i in range(self.ds.num_images):
                # calculate X_std
                X_std[i] = torch.sqrt(torch.clamp(X2_mean[i] - (X_mean[i]) ** 2,min=1e-8))
                # export X results
                torch.save(X_mean[i],os.path.join(self.stats_dir,f'{self.ds.ds_type}_X_mean_{i}.pt'))
                torch.save(X_std[i],os.path.join(self.stats_dir,f'{self.ds.ds_type}_X_std_{i}.pt'))
            # store X results
            self.ds.X_mean = X_mean
            self.ds.X_std = X_std
            # calculate, export and store y results
            y_std = torch.sqrt(torch.clamp(y2_mean - y_mean * y_mean,min=1e-8))
            self.ds.y_mean = y_mean
            torch.save(y_mean,os.path.join(self.stats_dir,f'{self.ds.ds_type}_y_mean.pt'))
            self.ds.y_std = y_std
            torch.save(y_std,os.path.join(self.stats_dir,f'{self.ds.ds_type}_y_std.pt'))
        
    def init_stats(self):
        if not os.path.exists(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_std.pt')):
            self.calculate_stats()
        else:
            self.ds.y_mean = torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_mean.pt'), weights_only=True, map_location='cpu')
            self.ds.y_std = torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_std.pt'), weights_only=True, map_location='cpu')
            self.ds.X_mean = []
            self.ds.X_std = []
            for i in range(self.ds.num_images):
                self.ds.X_mean.append(torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_mean_{i}.pt'), weights_only=True, map_location='cpu'))
                self.ds.X_std.append(torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_std_{i}.pt'), weights_only=True, map_location='cpu'))
        self.ds.init_positive_std_region()

    def set_stats(self,X_mean,X_std,y_mean,y_std):
        self.ds.X_mean = X_mean
        self.ds.X_std = X_std
        self.ds.y_mean = y_mean
        self.ds.y_std = y_std
        self.ds.init_positive_std_region()
    
    def export_stats(self):
        self._plot_X_stats()
        self._json_y_stats()

    def _plot_X_stats(self):
        for X_data, X_type in [(self.ds.X_mean,'mean'), (self.ds.X_std,'std')]:
            for i, image in enumerate(X_data):
                plt.figure()
                plt.imshow(image[0].numpy(),cmap='gray') # assume image is of shape (1, Hi, Wi)
                plt.colorbar(label='Value')
                base_filename = f'{self.ds.ds_type}_X_{X_type}_{i}.png'
                plt.savefig(os.path.join(self.stats_dir, base_filename))
                plt.close()

    def _json_y_stats(self):
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_mean.json'), 'w') as f:
            json.dump(self.ds.y_mean.tolist(), f)
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_std.json'), 'w') as f:
            json.dump(self.ds.y_std.tolist(), f)

