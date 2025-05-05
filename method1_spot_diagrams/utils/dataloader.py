import os
import time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import h5py
import glob

class OpticsDataset(Dataset):
    def __init__(self, data_path, max_samples=500000, filter_nan_by='ray_id', data_format='npz',filter_rays=0):
        self.data_path = data_path
        self.max_samples = max_samples
        self.filter_nan_by = filter_nan_by  # 'sample' or 'ray_id'
        self.data_format = data_format        # 'hdf5' or 'npz'
        
        # Step 1: Load the data into a dictionary.
        if data_format == 'hdf5':
            data_dict = self._load_from_hdf5()
        elif data_format == 'npz':
            data_dict = self._load_from_npz()
        else:
            raise ValueError(f"Unsupported data format: {data_format}")

        # Step 2: Apply NaN filtering and normalization in separate functions.
        data_dict = self._apply_nan_filter(data_dict, self.filter_nan_by)
        data_dict = self._apply_normalization(data_dict)
        
        
        # Set attributes from the processed dictionary.
        self.inputs = data_dict['inputs']
        self.outputs = data_dict['outputs']
        self.num_samples = self.inputs.shape[0]
        self.input_dim = self.inputs.shape[1]
        self.output_dim = self.outputs.shape[1]
        self.input_mean = data_dict['input_mean']   # Added
        self.input_std = data_dict['input_std']     # Added
        self.output_mean = data_dict['output_mean']   # Added
        self.output_std = data_dict['output_std']
        self.NaN_rays_id = data_dict['NaN_rays_id']
        
        print(f"Dataset initialized with {self.num_samples} samples")
        print(f"  Input dimension: {self.input_dim}")
        print(f"  Output dimension: {self.output_dim}")

    def _load_from_npz(self):
        # Define a file path to store the stacked dictionary.
        stacked_data_path = os.path.join(self.data_path, "stacked_data.npz")
        
        # If the stacked file exists, load it directly.
        if os.path.exists(stacked_data_path):
            print(f"Loading stacked data from {stacked_data_path}")
            data = np.load(stacked_data_path)
            data_dict = {key: data[key] for key in data.keys()}
            #print the shape of the inputs and outputs
            print(f"Inputs shape: {data_dict['inputs'].shape}")
            print(f"Outputs shape: {data_dict['outputs'].shape}")
            return data_dict
        
        # If not, load individual NPZ files.
        print(f"Loading NPZ files from directory: {self.data_path}")
        start_time = time.time()

        files = [f for f in os.listdir(self.data_path) if f.endswith('.npz')]
        files.sort(key=lambda x: int(x.split('.')[0]))
        num_files = min(len(files), self.max_samples)
        print(f"Found {len(files)} files, loading {num_files} files.")

        all_inputs = []
        all_outputs = []

        for i in range(num_files):
            file_path = os.path.join(self.data_path, files[i])
            try:
                file_data = np.load(file_path)
            except Exception as e:
                print(f"Error loading file {file_path}: {e}")
                continue

            # Swap keys:
            # Spots (to be used as network input) are stored in 'output'
            # Faults vector (network output) are stored in 'input'
            spots = file_data['output']         
            faults_vector = file_data['input']    # e.g., shape (20,)

            # Ensure each file contributes a sample dimension.
            if faults_vector.ndim == 1:
                faults_vector = faults_vector[np.newaxis, :]
            if spots.ndim == 1:
                spots = spots[np.newaxis, :]
            else:
                spots = spots.reshape(1, -1)

            all_inputs.append(spots)
            all_outputs.append(faults_vector)

        stacked_input = np.vstack(all_inputs)
        stacked_output = np.vstack(all_outputs)

        print(f"Stacked inputs shape: {stacked_input.shape}")
        print(f"Stacked outputs shape: {stacked_output.shape}")
        print(f"NPZ loading completed in {time.time() - start_time:.2f} seconds")
        
        # Save the stacked dictionary for future use.
        np.savez(stacked_data_path, inputs=stacked_input, outputs=stacked_output)
        print(f"Stacked data saved to {stacked_data_path}")
        
        return {'inputs': stacked_input, 'outputs': stacked_output}

    def _load_from_hdf5(self):
        print(f"Loading from HDF5 file: {self.data_path}")
        start_time = time.time()
        
        with h5py.File(self.data_path, 'r') as f:
            total_samples = f['inputs_united'].shape[0]
            num_samples = min(total_samples, self.max_samples)
            faults_vector = f['inputs_united'][:num_samples]
            spots = f['outputs_united'][:num_samples]
            spots = spots.reshape(num_samples, -1)
            inputs = spots
            outputs = faults_vector
        
        print(f"HDF5 loaded: inputs shape: {inputs.shape}, outputs shape: {outputs.shape}")
        print(f"HDF5 loading completed in {time.time() - start_time:.2f} seconds")
        return {'inputs': inputs, 'outputs': outputs}

    def _apply_nan_filter(self, data_dict, filter_nan_by):
        inputs = data_dict['inputs']
        outputs = data_dict['outputs']

        if filter_nan_by == 'sample':
            # Check if outputs are multi-dimensional
            if outputs.ndim > 2:
                output_mask = ~np.isnan(outputs).any(axis=tuple(range(1, outputs.ndim)))
            else:
                output_mask = ~np.isnan(outputs).any(axis=1) if outputs.ndim > 1 else ~np.isnan(outputs)
            
            input_mask = ~np.isnan(inputs).any(axis=1) if inputs.ndim > 1 else ~np.isnan(inputs)
            mask = input_mask & output_mask

            print(f"Filtering NaNs by sample: removed {np.sum(~mask)} samples out of {len(inputs)}")
            inputs = inputs[mask]
            outputs = outputs[mask]

        elif filter_nan_by == 'ray_id':
            mask = ~np.isnan(inputs).any(axis=0)
            print(f"Filtering NaNs by ray_id: removed {np.sum(~mask)} rays")
            inputs = inputs[:, mask]


        else:
            raise ValueError(f"Unknown filter_nan_by mode: {filter_nan_by}")
        
        data_dict['inputs'] = inputs
        data_dict['outputs'] = outputs
        data_dict['NaN_rays_id'] = mask if 'mask' in locals() else np.ones(inputs.shape[1], dtype=bool)

        return data_dict

    
    def _apply_normalization(self, data_dict):
        inputs = data_dict['inputs']
        outputs = data_dict['outputs']
        input_mean = np.mean(inputs, axis=0)
        input_std = np.std(inputs, axis=0)
        output_mean = np.mean(outputs, axis=0)
        output_std = np.std(outputs, axis=0)
        output_std = np.where(output_std < 1e-8, 1.0, output_std)
        inputs_norm = (inputs - input_mean) / input_std
        outputs_norm = (outputs - output_mean) / output_std
        
        
        data_dict['inputs'] = inputs_norm
        data_dict['outputs'] = outputs_norm
        data_dict['input_mean'] = input_mean
        data_dict['input_std'] = input_std
        data_dict['output_mean'] = output_mean
        data_dict['output_std'] = output_std
        return data_dict

    

    def __len__(self):
        return self.inputs.shape[0]

    def __getitem__(self, idx):
        X = torch.tensor(self.inputs[idx], dtype=torch.float32)
        y = torch.tensor(self.outputs[idx], dtype=torch.float32)
        return X, y

def get_dataloaders(data_path, max_samples=500000, filter_nan_by='sample', batch_size=256, data_format='npz'):
    train_ratio = 0.8
    num_workers = 8
    seed = 42

    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = OpticsDataset(data_path, max_samples=max_samples, filter_nan_by=filter_nan_by, data_format=data_format)
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size

    indices = list(range(total_size))
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_sampler = SubsetRandomSampler(train_indices)
    val_sampler = SubsetRandomSampler(val_indices)

    train_loader = DataLoader(dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(dataset, batch_size=batch_size, sampler=val_sampler, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader


def unnormalize(tensor, mean, std):
    """
    Unnormalize a tensor using mean and standard deviation.
    
    Args:
        tensor (torch.Tensor): Normalized tensor
        mean (torch.Tensor): Mean used for normalization
        std (torch.Tensor): Standard deviation used for normalization
    
    Returns:
        torch.Tensor: Unnormalized tensor
    """
    return tensor * std + mean