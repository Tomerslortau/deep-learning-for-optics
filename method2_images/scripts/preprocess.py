import numpy as np
import h5py
import matplotlib.pyplot as plt
import json
import cv2
from tqdm import tqdm
import os
import gc
import argparse

"""

Preprocessing pipeline for large lens datasets stored in HDF5 files:
- Extracts non-black regions from each image
- Crops and resizes images to standard sizes
- Saves processed data and metadata back to HDF5
Also generates example visualization images for verification.

"""


def _get_metadata(i,image:np.array,h_max: int,w_max: int,threshold:float = 0):
    non_black_pixels = np.argwhere(image > threshold)  # Find non-black pixels across all channels
    if len(non_black_pixels) == 0: # side-note: non_black_pixels.size = len * len(image.shape)
        raise ValueError(f"No non-black pixels found in image {i}") # All images should have signal
    (y_min, x_min), (y_max, x_max) = (non_black_pixels[:,0].min(),non_black_pixels[:,1].min()),(non_black_pixels[:,0].max(),non_black_pixels[:,1].max())
    height = y_max - y_min + 1
    width = x_max - x_min + 1
    h_max = max(h_max, int(height))
    w_max = max(w_max, int(width))
    return [x_min, y_min, width, height],h_max,w_max

def _compute_metadata(ds_idx:int, images:h5py.Dataset, output_metadata_list: h5py.Dataset | np.ndarray, new_data_from:int ,new_data_to:int, threshold: float):
    """
    Computes metadata for a range of images in an HDF5 dataset.

    Iterates over the specified range of image indices, computes metadata for each image,
    and tracks the maximum height and width encountered. Periodically triggers garbage collection
    to manage memory usage.

    Args:
        images (h5py.Dataset): The dataset containing image data.
        new_data_from (int): The starting index (inclusive) of the images to process.
        new_data_to (int): The ending index (exclusive) of the images to process.

    Returns:
        tuple: A tuple containing:
            - output_metadata_list (h5py.Dataset or np.ndarray): List of metadata for each processed image.
            - h_max (int): The maximum image height encountered.
            - w_max (int): The maximum image width encountered.

    Notes:
        - Assumes the existence of variables/functions: `output_metadata_list`, `ds_idx`, `threshold`, `_get_metadata`, and `gc`.
        - Uses tqdm for progress visualization.
        - Intended for internal use.
    """
    h_max, w_max = 0,  0
    for i in tqdm(range(new_data_from,new_data_to),desc=f'calculate metadata_list for analysis {ds_idx} for new data {new_data_from}->{new_data_to}'):  # Process each sample independently
        image = images[i]
        output_metadata_list[i], h_max, w_max = _get_metadata(i,image,h_max,w_max,threshold)
        if i % 4096 == 0:
            gc.collect()
    return output_metadata_list, h_max, w_max

def _store_resized_images(images, real_images, output_metadata_list, tmp_crop_start, new_data_to, \
                             h_max, w_max, ds_idx, threshold, example_pics_dir):
    """
    Crops, normalizes, resizes, and stores images in the output dataset.

    Args:
        images (h5py.Dataset or np.ndarray): Input images dataset.
        real_images (h5py.Dataset or np.ndarray): Output dataset to store processed images.
        output_metadata_list (np.ndarray): Metadata for cropping each image.
        tmp_crop_start (int): Start index for processing images.
        new_data_to (int): End index for processing images.
        h_max (int): Target height for resizing.
        w_max (int): Target width for resizing.
        ds_idx (int): Index of the current dataset/analysis.
        threshold (float): Threshold used for cropping (for filename).
        example_pics_dir (str): Directory to save example images.

    Returns:
        None
    """
    for i in tqdm(range(tmp_crop_start, new_data_to), desc=f'crop to {h_max}x{w_max} metadata_list for analysis {ds_idx}'):
        x_start, y_start, width, height = output_metadata_list[i][:4].astype(int)
        x_end, y_end = x_start + width, y_start + height
        real_image = images[i, y_start:y_end, x_start:x_end]
        energy_max = real_image.max()  # as real_image includes all values above some threshold, it contains also the maximal value of the image
        real_image = real_image / energy_max
        real_image = cv2.resize(real_image, (w_max, h_max), interpolation=cv2.INTER_LINEAR)
        real_images[i] = real_image * energy_max
        if i == 0:
            plt.figure()
            plt.imshow(real_image, cmap='gray')
            output_pic_filename = os.path.join(example_pics_dir, f'0_screen_{ds_idx}_threshold_{threshold}_0_wvl_465.png')
            plt.savefig(output_pic_filename)
            plt.close()
        if i % 4096 == 0:
            gc.collect()


def create_real_images(input_filename: str, output_filename: str, new_data_from: int, new_data_to: int,
                        example_pics_dir: str, thresholds: list[float], max_sizes: list[list[int]]):
    """
    Processes and stores real images from an input HDF5 file to an output HDF5 file, resizing and cropping as needed,
    and updating associated metadata. Handles incremental updates and resizing of datasets to accommodate new images.

    Args:
        input_filename (str): Path to the input HDF5 file containing the original images.
        output_filename (str): Path to the output HDF5 file where processed images and metadata will be stored.
        new_data_from (int): Start index for the range of images to process from the input dataset.
        new_data_to (int): End index (exclusive) for the range of images to process. If -1, processes until the end.
        example_pics_dir (str): Directory path where example images may be saved for inspection or debugging.
        thresholds (list[float]): List of threshold values (one per dataset) used for processing images.
        max_sizes (list[list[int]]): List of [height, width] pairs representing the maximum sizes for each dataset.
                                    This list is updated in-place to reflect any new maximum sizes encountered.

    Returns:
        list[list[int]]: Updated list of [height, width] pairs for each dataset, reflecting the maximum image sizes
                            after processing.
    """
    with h5py.File(input_filename,'r') as hf_in:
        mode = 'r+' if new_data_from > 0 else 'w'
        with h5py.File(output_filename,mode) as hf_out:
            for ds_idx,ds_name in enumerate(hf_in):
                tmp_crop_start = new_data_from
                ds_tmp_images_name = f'images_{ds_idx}'
                images = hf_in[ds_name]
                if new_data_to == -1:
                    new_data_to = images.shape[0]
                threshold = thresholds[ds_idx]
                if new_data_from == 0:
                    N = images.shape[0]
                    output_metadata_list = np.zeros((N,4))
                if new_data_from > 0:
                    output_metadata_list = hf_out[f'metadata_list_{ds_idx}']
                    output_metadata_list.resize(new_data_to,axis=0)
                output_metadata_list, h_max, w_max = _compute_metadata(ds_idx, images, output_metadata_list, new_data_from, new_data_to, threshold)
                if len(max_sizes) <= ds_idx:
                    max_sizes.append([h_max,w_max])
                else:
                    old_h_max, old_w_max = max_sizes[ds_idx]
                    assert hf_out[f'images_{ds_idx}'].shape[-2] == old_h_max and hf_out[f'images_{ds_idx}'].shape[-1] == old_w_max, 'Errored max_sizes list'
                    h_max, w_max = max(old_h_max,h_max), max(old_w_max,w_max)
                    max_sizes[ds_idx] = [h_max,w_max]
                if new_data_from == 0:
                    hf_out.create_dataset(f'metadata_list_{ds_idx}',data=output_metadata_list,maxshape=(None,5),chunks=(1,5),compression='gzip')
                    hf_out.create_dataset(f'images_{ds_idx}',(new_data_to,h_max,w_max),maxshape=(None,h_max,w_max),chunks=(1,h_max,w_max),compression='gzip')
                else:
                    hf_out[f'images_{ds_idx}'].resize(new_data_to,axis=0)
                    old_h_max, old_w_max = hf_out[f'images_{ds_idx}'].shape[-2:]
                    h_max, w_max = max(old_h_max,h_max), max(old_w_max,w_max)
                    if h_max > old_h_max or w_max > old_w_max:
                        tmp_crop_start = 0
                        ds_tmp_images_name = f'tmp_images_{ds_idx}'
                        if ds_tmp_images_name not in hf_out.keys():
                            hf_out.create_dataset(ds_tmp_images_name,(new_data_to,h_max,w_max),maxshape=(None,h_max,w_max),chunks=(1,h_max,w_max),compression='gzip')
                real_images = hf_out[ds_tmp_images_name]
                _store_resized_images(images, real_images, output_metadata_list, tmp_crop_start, new_data_to, \
                                        h_max, w_max, ds_idx, threshold, example_pics_dir)
                if ds_tmp_images_name != f'images_{ds_idx}':
                    # move ds_tmp_images_name dataset to old 'images_{ds_idx}'
                    # delete old 'images_{ds_idx}' dataset
                    del hf_out[f'images_{ds_idx}']
                    # rename ds_tmp_images_name to 'images_{ds_idx}'
                    hf_out.move(ds_tmp_images_name,f'images_{ds_idx}')
    return max_sizes

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Process HDF5 data with analysis thresholds and metadata.")

    parser.add_argument('--input_filename', type=str, required=True,help='Input HDF5 filename')
    parser.add_argument('--output_filename', type=str, required=True,help='Output HDF5 filename')
    parser.add_argument('--new_data_from', type=int, default=0, help='Start index for new data')
    parser.add_argument('--new_data_to', type=int, default=-1, help='End index for new data (-1 implies end index of the --input_filename)')
    parser.add_argument('--thresholds_filename', type=str, required=True, help='Thresholds JSON filename')
    parser.add_argument('--max_sizes_filename', type=str, required=True, help='Max sizes JSON filename')
    parser.add_argument('--example_0_pics_dir', type=str, required=True, help='Directory for example 0 pictures')
    parser.add_argument('--thresholds', type=float, nargs='*', help='Thresholds for each analysis (if thresholds file is missing)')

    args = parser.parse_args()
    # === Argument Validation ===
    if not os.path.exists(args.input_filename):
        args.input_filename = os.path.join(os.getcwd(),args.input_filename)
        args.output_filename = os.path.join(os.getcwd(),args.output_filename)
        args.thresholds_filename = os.path.join(os.getcwd(),args.thresholds_filename)
        args.max_sizes_filename = os.path.join(os.getcwd(),args.max_sizes_filename)
        args.example_0_pics_dir = os.path.join(os.getcwd(),args.example_0_pics_dir)
    assert os.path.exists(args.input_filename), f"Input file {args.input_filename} does not exist"
    if os.path.exists(args.output_filename):
        ans = input(f'Are you sure you want to overwrite {args.output_filename} from {args.new_data_from}? (Y/[N])')
        if ans != 'Y':
            raise RuntimeError(f'Please pass a different output file from {args.output_filename} unless \
                                    you want to overwrite it from {args.new_data_from}')

    with h5py.File(args.input_filename) as hf:
        analyses_num = len(hf.keys())


    # === Making dirs for Example 0 Pics Directory ===
    os.makedirs(args.example_0_pics_dir,exist_ok=True)

    # === Thresholds Handling ===
    if not os.path.exists(args.thresholds_filename):
        assert len(args.thresholds) >= analyses_num, f'Please provide all {analyses_num} thresholds for the datasets in the input file.'
        with open(args.thresholds_filename, 'w') as f:
            json.dump(args.thresholds, f)
        ts = args.thresholds
    else:
        with open(args.thresholds_filename, 'r') as f:
            ts = json.load(f)

    # === Max Sizes Handling ===
    if os.path.exists(args.max_sizes_filename) and args.new_data_from > 0:
        with open(args.max_sizes_filename, 'r') as f:
            max_sizes = json.load(f)
    else:
        max_sizes = []

    # === Main Processing ===
    max_sizes = create_real_images(
        args.input_filename,
        args.output_filename,
        args.new_data_from,
        args.new_data_to,
        args.example_0_pics_dir,
        ts,
        max_sizes
    )

    # === Save Updated Max Sizes ===
    with open(args.max_sizes_filename, 'w') as f:
        json.dump(max_sizes, f)