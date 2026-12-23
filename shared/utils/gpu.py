# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Is this device a GPU that WanGP drives (NVIDIA or AMD through torch.cuda, Intel through torch.xpu)?

Use is_gpu() where the question is "GPU or CPU": autocast, FP16 instead of FP32, synchronising, freeing the cache,
the attention paths. Code that needs NVIDIA itself (its CUDA kernels, CUDA graphs, a compute capability) keeps
testing device.type == "cuda": on Intel GPUs that answers no, which is what it should answer.
"""
import torch

GPU_TYPES = ("cuda", "xpu")


def is_gpu(device):
    """True for a GPU device, a tensor on one, or a device string such as "cuda:0"; False for the CPU, MPS and None."""
    if device is None:
        return False
    if isinstance(device, torch.Tensor):
        device = device.device
    elif not isinstance(device, torch.device):
        device = torch.device(device)
    return device.type in GPU_TYPES
