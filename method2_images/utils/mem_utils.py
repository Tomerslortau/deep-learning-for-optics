from functools import wraps
import gc
import torch

"""

Utility module for memory management.
Defines a decorator to automatically clean up CUDA memory and trigger Python garbage collection
after specific function calls.

"""

def clean_cuda_cache_and_gc(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        torch.cuda.empty_cache()
        gc.collect()
        return result
    return wrapper
