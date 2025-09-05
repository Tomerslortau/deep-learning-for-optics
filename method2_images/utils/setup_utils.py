required_structure = {
    "dataset": ["images_file", "labels_file", "stats_dir", "seed", "std_threshold", "truncate_to"],
    "model": ["lr", "optimizer", "weight_decay", "lr_scheduler_factor",  "patience", "mode", "init_checkpoint", "gradient_accumulation_steps",
                "num_epochs"],
    "torch": ["port", "seed", "devices"],
    "dataloader": ["stats_batch_size", "train_batch_size", "num_workers", "pin_memory", "persistent_workers", "prefetch_factor"],
    "results":["losses_plots", "labels_and_preds", "checkpoints"]
}

class Params(object):
    def __init__(self,params:dict, required_keys, key):
        if params.keys() != set(required_keys):
            raise ValueError(f"Expected keys: {set(required_keys)}, but got: {set(params.keys())}")
        for (key, val) in params.items():
            setattr(self,key,val)

class Setup(object):
    def __init__(self,setup:dict):
        if setup.keys() != required_structure.keys():
            raise ValueError(f"Expected keys: {set(required_structure.keys())}, but got: {set(setup.keys())}")
        for (key, params) in setup.items():
            setattr(self, key, Params(params, required_structure[key], key))

def create_setup_object(setup_dict:dict):
    return Setup(setup_dict)

