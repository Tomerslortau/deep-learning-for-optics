import torch
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

"""

Module to calculate, load, and export dataset statistics:
- Computes means and standard deviations for images, metadata, and labels
- Stores statistics to disk for reuse
- Includes plotting and JSON export for analysis
Used for dataset normalization during model training.

"""



class Stats:
    def __init__(self,ds,dl):
        self.ds = ds
        self.dl = dl
        self.stats_dir = ds.stats_dir

    def calculate_stats(self):
        with torch.no_grad():
            #x_shapes = [ds.shape[1:] for ds in self.ds.images_datasets]
            images_shapes = [self.ds.f_images[ds_name].shape[1:] for ds_name in self.ds.images_ds_names]
            y_shape = self.ds.labels_shape # self.ds.f_labels['labels'].shape[1:]
            X_mean = [[torch.zeros(img_shape) for img_shape in images_shapes],[torch.zeros(self.ds.metadata_size) for _ in self.ds.metadata_ds_names]]
            X2_mean = [[torch.zeros(img_shape) for img_shape in images_shapes],[torch.zeros(self.ds.metadata_size) for _ in self.ds.metadata_ds_names]]
            X_std = [[torch.zeros(img_shape) for img_shape in images_shapes],[torch.zeros(self.ds.metadata_size) for _ in self.ds.metadata_ds_names]]
            y_mean = torch.zeros(y_shape)
            y2_mean = torch.zeros(y_shape)
            y_std = torch.zeros(y_shape)
            # caculate X_mean, X_std, y_mean, y_std
            size = len(self.ds)
            sqrt_size = np.sqrt(size)
            for batch_num,(images, metadata_list, labels) in enumerate(tqdm(self.dl, desc='calc X_mean,y_mean', unit='batch')):
                p = labels.shape[0] / size
                # calc y_mean, y2_mean
                y_mean += p * labels.mean(dim=0)
                y2_mean += torch.norm(labels / sqrt_size,dim=0)**2
                
                # calc X_mean, X2_mean
                for i in range(self.ds.num_images):
                    curr_images = images[i]
                    X_mean[0][i] += p * curr_images.mean(dim=0)
                    X2_mean[0][i] += torch.norm(curr_images / sqrt_size,dim=0)**2
                    curr_metadata_list = metadata_list[i]
                    X_mean[1][i] += p * curr_metadata_list.mean(dim=0)
                    X2_mean[1][i] += torch.norm(curr_metadata_list / sqrt_size,dim=0)**2
                
            for i in range(self.ds.num_images):
                # calculate X_std
                for j in range(2):
                    X_std[j][i] = torch.sqrt(torch.clamp(X2_mean[j][i] - (X_mean[j][i]) ** 2,min=1e-8))
                    # export X results
                    torch.save(X_mean[j][i],os.path.join(self.stats_dir,f'{self.ds.ds_type}_X_mean_{j}_{i}.pt'))
                    torch.save(X_std[j][i],os.path.join(self.stats_dir,f'{self.ds.ds_type}_X_std_{j}_{i}.pt'))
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
            self.ds.X_mean = [[], []]
            self.ds.X_std = [[], []]
            for i in range(self.ds.num_images):
                for j in range(2):
                    self.ds.X_mean[j].append(torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_mean_{j}_{i}.pt'), weights_only=True, map_location='cpu'))
                    self.ds.X_std[j].append(torch.load(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_std_{j}_{i}.pt'), weights_only=True, map_location='cpu'))

    def set_stats(self,X_mean,X_std,y_mean,y_std):
        self.ds.X_mean = X_mean
        self.ds.X_std = X_std
        self.ds.y_mean = y_mean
        self.ds.y_std = y_std
    
    def export_stats(self):
        self._plot_X0_stats()
        self._json_X1_y_stats()

    def _plot_X0_stats(self):
        for X_data, X_type in [(self.ds.X_mean[0],'mean'), (self.ds.X_std[0],'std')]:
            for i, image in enumerate(X_data):
                plt.figure()
                plt.imshow(image.numpy(),cmap='gray')
                plt.colorbar(label='Value')
                base_filename = f'{self.ds.ds_type}_X_{X_type}_0_{i}.png'
                plt.savefig(os.path.join(self.stats_dir, base_filename))
                plt.close()

    def _json_X1_y_stats(self):
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_mean.json'), 'w') as f:
            json.dump(self.ds.y_mean.tolist(), f)
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_y_std.json'), 'w') as f:
            json.dump(self.ds.y_std.tolist(), f)
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_mean_1.json'), 'w') as f:
            json.dump([vec.tolist() for vec in self.ds.X_mean[1]], f)
        with open(os.path.join(self.stats_dir, f'{self.ds.ds_type}_X_std_1.json'), 'w') as f:
            json.dump([vec.tolist() for vec in self.ds.X_std[1]], f)
            
        
