import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import json
from torch.utils.data import DataLoader

"""

Defines a PyTorch Dataset and DataLoader generator for multi-image and faults (treated as labels) datasets
stored in HDF5 format.
Supports data normalization, dataset shuffling, and split generation for train/test datasets.
Handles special dataset pickling for multiprocessing.

"""

class ImagesFaultsDataset(Dataset):
    def __init__(self, dataset_setup, ds_type=None):
        '''
        This class is a Dataset Class for loading examples from cropped images dataset and its corresponding labels. 
        '''
        # load dataset setup from dataset_setup
        self.images_file = dataset_setup.images_file
        self.labels_file = dataset_setup.labels_file
        self.stats_dir = os.path.join(os.getcwd(),dataset_setup.stats_dir)
        truncate_to = dataset_setup.truncate_to
        # save dataset type (train/test)
        self.ds_type = ds_type
        self.f_images = None
        self.f_labels = None
        self.start = 0
        self.X_mean = None  # by default
        self.X_std = None  # by default
        self.y_mean = None
        self.y_std = None
        # Open the HDF5 files
        self.images_filename = self.images_file
        self.f_images = h5py.File(self.images_filename, 'r', swmr=True)
        self.labels_filename = self.labels_file
        self.f_labels = h5py.File(self.labels_filename, 'r', swmr=True)
        # Store images file datasets names
        images_file_ds_count = len(self.f_images)
        # Assume images_ds_count is positive and even (number of images datasets ==  number of metadata_list datasets)
        self.num_images = images_file_ds_count // 2
        self.images_ds_names = [f'images_{i}' for i in range(self.num_images)]
        self.metadata_ds_names = [f'metadata_list_{i}' for i in range(self.num_images)]
        # Store data for later usage
        self.metadata_size = self.f_images[self.metadata_ds_names[0]].shape[1]
        num_visible_samples = self.f_labels['labels'].shape[0]  # Number of samples
        labels_raw_shape = self.f_labels['labels'].shape[1] * self.f_labels['labels'].shape[2] # (number of elements) * (number of faulted coordinates)
        labels_shape = self.f_labels['labels'].shape[1:]
        # Truncate the dataset if needed
        if truncate_to is not None:
            num_visible_samples = min(num_visible_samples, truncate_to)
        self.num_visible_samples = num_visible_samples
        # Define indexes order if seed is given
        if dataset_setup.seed is not None:
            self.indexes = self.shuffle(dataset_setup.seed)
        else:
            # assume that no shuffle is needed
            self.indexes = None
        
        test_size = num_visible_samples // 5

        if ds_type == 'test':
            self.length = test_size
            self.start += num_visible_samples - test_size
        else:  # ds_type is considered train
            assert ds_type == 'train'
            self.length = num_visible_samples - test_size

        self.labels_shape = labels_shape

    def shuffle(self,seed:int):
        rng = np.random.default_rng(seed)
        indexes = np.arange(self.num_visible_samples)
        rng.shuffle(indexes)
        return indexes

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        sub_idx = idx + self.start
        # If (shuffled) indexes are provided, use them to get the correct index
        if self.indexes is not None:
            sub_idx = int(self.indexes[sub_idx])
        # Load label
        label = self.f_labels['labels'][sub_idx]
        # Convert label from numpy to torch tensor
        label = torch.from_numpy(label).float()
        # Normalize label
        if self.y_mean is not None and self.y_std is not None:
            label = (label - self.y_mean) / self.y_std
        # Load and normalize all image datasets for this sample
        images = []
        metadata_list = []
        for i,image_ds_name in enumerate(self.images_ds_names):
            # load image tensor
            img_data = self.f_images[image_ds_name][sub_idx] # Shape: (N_channels, N_pixels_x, N_pixels_y)
            img_tensor = torch.from_numpy(img_data).float()
            # load metadata tensor
            # assume metadata_ds_name = f'metadata_list_{i}'
            metadata_data = self.f_images[self.metadata_ds_names[i]][sub_idx]  # Shape: (N_channels, N_pixels_x, N_pixels_y)
            metadata_tensor = torch.from_numpy(metadata_data).float()
            if self.X_mean is not None and self.X_std is not None:
                img_tensor = torch.nan_to_num((img_tensor - self.X_mean[0][i]) / self.X_std[0][i],nan=0.0)
                metadata_tensor = (metadata_tensor - self.X_mean[1][i][:self.metadata_size]) / self.X_std[1][i][:self.metadata_size]
            images.append(img_tensor)
            metadata_list.append(metadata_tensor)
        return images, metadata_list, label

    def collate_fn(self,batch):
        # Unpack batch into lists of list_of_images_batch, lists of list_of_metadata_batch and labels
        list_of_images_batch, list_of_metadata_list_batch, labels = zip(*batch)
        # Stack each image examples separately
        # Assuming each list_of_images has the same length
        images = [
            torch.stack([list_of_images[i] for list_of_images in list_of_images_batch],dim=0)
            for i in range(self.num_images)
        ]
        # Stack each metadata examples separately
        # Assuming each list_of_metadata_list has the same length
        metadata_list = [
                torch.stack([list_of_metadata_list[i] for list_of_metadata_list in list_of_metadata_list_batch],dim=0)
                for i in range(self.num_images)
            ]
        # Convert labels to a single tensor
        labels = torch.stack(labels,dim=0)
        
        return images, metadata_list, labels


    def close(self):
        if self.f_images is not None:
            self.f_images.close()
            self.f_images = None
        if self.f_labels is not None:
            self.f_labels.close()
            self.f_labels = None

    def init(self):
        if self.f_images is None:
            self.f_images = h5py.File(self.images_filename, 'r', swmr=True)
        if self.f_labels is None:
            self.f_labels = h5py.File(self.labels_filename, 'r', swmr=True)

    def __getstate__(self):
        """Exclude h5py file objects from pickling."""
        state = self.__dict__.copy()
        state['f_images'] = None  # Remove h5py objects from the pickle
        state['f_labels'] = None
        return state

    def __setstate__(self, state):
        """Reopen h5py files after unpickling."""
        self.__dict__.update(state)
        self.init()
    def __repr__(self):
        return f"<ImagesFaultsDataset type={self.ds_type}, num_images={self.num_images}, size={self.length}>"

        

class ImagesFaultsDataLoaderGenerator:
    def __init__(self,setup_dl,world_size):
        self.num_workers = setup_dl.num_workers
        self.pin_memory = setup_dl.pin_memory
        self.persistent_workers = setup_dl.persistent_workers
        self.prefetch_factor = setup_dl.prefetch_factor
        if self.prefetch_factor is None and self.num_workers > 0:
            self.prefetch_factor = 2 * self.num_workers
        self.stats_batch_size = setup_dl.stats_batch_size
        self.train_batch_size = setup_dl.train_batch_size
        self.world_size = world_size
    def generate(self,ds:ImagesFaultsDataset, stat_mode, sampler):
        # assume that sampler is None implies DataLoader is used for Statistics calculation on one machine
        num_workers = self.num_workers
        if stat_mode:
            batch_size = self.stats_batch_size
            num_workers *= self.world_size
            shuffle = False
        else:
            batch_size = self.train_batch_size    
            shuffle = sampler is None
        return DataLoader(ds,sampler=sampler, batch_size=batch_size, shuffle=shuffle,
                            num_workers=num_workers,pin_memory=self.pin_memory,
                            persistent_workers=self.persistent_workers,prefetch_factor=self.prefetch_factor,
                            collate_fn=ds.collate_fn)
