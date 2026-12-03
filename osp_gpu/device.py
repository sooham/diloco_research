"""Conservative FP32 setup shared by training and evaluation processes."""
import os
import resource
import sys
import torch


def setup(device='cpu'):
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.fp32_precision = 'ieee'
    torch.backends.cuda.matmul.fp32_precision = 'ieee'
    torch.backends.cudnn.conv.fp32_precision = 'ieee'
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if device != 'cpu':
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization')
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)


def synchronize(device):
    if device != 'cpu':
        torch.cuda.synchronize(device)


def memory(device):
    return {'rss_peak_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
            'cuda_peak_allocated': torch.cuda.max_memory_allocated(device) if device != 'cpu' else 0,
            'cuda_peak_reserved': torch.cuda.max_memory_reserved(device) if device != 'cpu' else 0}
