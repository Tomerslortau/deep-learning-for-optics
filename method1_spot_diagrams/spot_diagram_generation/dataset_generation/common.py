import typing
import numpy as np
import concurrent.futures
from tqdm import tqdm
import os
import subprocess
from dataclasses import dataclass

class FaultModel(typing.Protocol):
    def get_spot_changed(self, inputs_sample: typing.Dict[str, np.ndarray]) -> typing.Optional[typing.List]:
        pass


@dataclass
class PTheta(object):
    """Represents the initial point for a trace (height + dir)"""

    p: float
    ϑ_rad: float


def reshape_list(original_list, A, B, C):
    # AxBxC to AxCxB
    if len(original_list) != A * B * C:
        raise ValueError("Input list size does not match the dimensions AxBxC")

    # Reshape the list into AxCxB
    reshaped_list = [original_list[(a * B + b) * C + c] for a in range(A) for c in range(C) for b in range(B)]

    return reshaped_list

def get_git_commit_hash():
    try:
        # Run 'git rev-parse HEAD' command to get the current commit hash
        commit_hash = subprocess.check_output(['git', 'rev-parse', 'HEAD'], universal_newlines=True).strip()
        return commit_hash
    except subprocess.CalledProcessError:
        return None


# utility functions for dealing with data structures during generation
def dict_of_arrays_item(doa, i):
    return dict([(k, doa[k][i]) for k in doa.keys()])

def keys_values_dict(keys, *values):
    return dict([(k, --v) for k, v in zip(keys, values)])

def append_item_to_dict_of_lists(dol, item):
    for k in dol.keys(): # separate to function
        dol[k].append(item[k])

def func_parallel(model: FaultModel, input_sample):
    return (input_sample, model.get_spot_changed(input_sample))


def gen_dataset_w_input(N, 
                        inputs,
                        model: FaultModel,
                        parallel=False,
                        save_dir_checkpointed: typing.Optional[str] =None,
                        start_from = 0):
    
    inputs_valid = dict([(k, []) for k in inputs.keys()]) # dict of lists
    outputs = [] # list of arrays
    errors = [] # stores just a count but it gave weird errors as int, so let's make it a list (length is error count)
   
    if save_dir_checkpointed is None: # save to file at the end
        def check_add_output(input_item, output, idx):
            if output is None:
                errors.append(None)
                print(f"error for {input_item}")
            else:
                append_item_to_dict_of_lists(inputs_valid, input_item)
                outputs.append(output)
    else: # save in a directory while in progress
        os.makedirs(save_dir_checkpointed, exist_ok=(start_from > 0)) # can write to same dir if user asked to start from a sample - probably continuing from a crash
        def check_add_output(input_item, output, idx):
            if output is None:
                errors.append(None)
                print(f"error for {input_item}")
            elif isinstance(output, dict):
                spots = output["spots"]
                this_input = dict_of_arrays_item(inputs, idx)
                inputs_united = np.concatenate([np.array(this_input[k]).flatten() for k in this_input.keys()], 0)
                outputs_united = np.concatenate([o[None, :] for o in spots], 0) # list (N) of lists (pos_count*w
                if "measures" not in output.keys():
                    np.savez_compressed(os.path.join(save_dir_checkpointed, f"{idx}.npz"), input=inputs_united, output=outputs_united)
                else:
                    measures = output["measures"]
                    np.savez_compressed(os.path.join(save_dir_checkpointed, f"{idx}.npz"), input=inputs_united, output=outputs_united, measures=measures)
            else:
                this_input = dict_of_arrays_item(inputs, idx)
                inputs_united = np.concatenate([np.array(this_input[k]).flatten() for k in this_input.keys()], 0)
                outputs_united = np.concatenate([o[None, :] for o in output], 0) # list (N) of lists (pos_count*w
                np.savez_compressed(os.path.join(save_dir_checkpointed, f"{idx}.npz"), input=inputs_united, output=outputs_united)
                #append_item_to_dict_of_lists(inputs_valid, input_item)
                #outputs.append(output)
        
    if parallel:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            futures = [executor.submit(func_parallel, model, dict_of_arrays_item(inputs, i)) for i in range(start_from, N)]
            for i, future in enumerate(tqdm(concurrent.futures.as_completed(futures), 
                                            desc="computing spot diagrams (parallel)",
                                            total=N-start_from),
                                       start=start_from):
                input_item, output = future.result()
                check_add_output(input_item, output, i)  
    else:
        func_serial = lambda input_sample: func_parallel(model, input_sample)
        for i in tqdm(range(start_from, N), desc="computing spot diagrams"):
            input_item = dict_of_arrays_item(inputs, i)
            _, output = func_serial(input_item)
            check_add_output(input_item, output, i)

    errors_count = len(errors)
    print(f"{errors_count} errors! res is {len(outputs)}")
    return inputs_valid, outputs

def join_outputs(outputs, pos_count, wvl_count, fovs_count):
    dim_spot = outputs[0][0].shape[0]
    N = len(outputs)
    outputs_joined = np.zeros((N, pos_count*wvl_count*fovs_count, dim_spot, 2))
    for i in range(N):
        outputs_joined[i] = np.concatenate([arr[np.newaxis, ...] for arr in outputs[i]])
    return outputs_joined, dim_spot
