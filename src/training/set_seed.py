import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)  # only affects subprocesses, see note below
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)              # also seeds all CUDA devices
    torch.cuda.manual_seed_all(seed)     # harmless; safe even without CUDA

    if deterministic:
        # Needed for deterministic cuBLAS ops. Must be set before the first CUDA call.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False