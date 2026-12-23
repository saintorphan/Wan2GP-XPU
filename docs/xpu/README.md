# WanGP on Intel GPUs (XPU)

WanGP runs on Intel Arc GPUs through PyTorch's XPU build. Developed and measured on an Arc Pro B70 (Battlemage, 32 GB)
under Ubuntu 24.04 with kernel 6.17 (the `xe` driver).

## Install

1. GPU driver and compute runtime. Kernel 6.17 or later has the `xe` driver for Battlemage. On Ubuntu 24.04 the archive's
   `intel-opencl-icd` is too old: take compute-runtime, IGC and Level Zero from the `kobuk-team/intel-graphics` PPA.
2. A separate virtual environment with PyTorch for XPU (CUDA and XPU builds cannot share one environment):
   ```
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
   pip install -r requirements.txt
   ```
   Tested with torch 2.16.0+xpu and triton-xpu 3.9.1.
3. Optional: [sageattention-xpu](https://github.com/saintorphan/sageattention-xpu), SYCL attention kernels on the XMX units,
   needed for Veda sparse attention.

Nothing is configured: `wgp.py` applies `shared/xpu/device_patch.py` when it finds a PyTorch built for XPU (no CUDA, no
ROCm) that sees an Intel GPU. On NVIDIA, AMD and Apple machines none of this code runs.

## How it works

- `torch.cuda` is served by `torch.xpu`, and `"cuda"` devices become `"xpu"`, so model code is unchanged.
- `torch.version.hip` is set to a marker: WanGP already treats ROCm as "torch.cuda without NVIDIA's driver", so CUDA
  graphs, the VMM allocator, mapped RAM, NVML and the CUDA-only libraries stay off and portable Triton paths are chosen.
- INT8 linear layers (Quanto INT8, INT8 ConvRot, the INT8 part of W4A8) run on the XMX units through oneDNN
  (`torch._int_mm`): `shared/kernels/xpu_int8.py`. The attention projections share one quantization of their input.
- "GPU or CPU?" questions go through `shared/utils/gpu.py`'s `is_gpu()`, true for `"cuda"` and `"xpu"`: the attention
  paths, autocast, FP16 choices, synchronisation. Code that needs NVIDIA itself (its CUDA kernels, CUDA graphs, a compute
  capability) keeps testing `device.type == "cuda"`, so it stays off on Intel. Triton runs on its Intel backend.
- mmgp: no host-memory registration on XPU, so pinned memory and asynchronous transfers are off (as on Apple), and the
  transfer-speed probe measures pageable copies (`pinned.PROBE_NEEDS_LOCK`).

## Measured on the Arc Pro B70

MiniMax H3 Singularity v1.3 INT8, 243 frames, same prompt and seed:

| Settings | End to end |
|---|---|
| DMAD 4 steps, h3_vae x2 upsampling, 1664x960 | 145 s |
| DWD (pi-H3 1.5) 2 steps, 832x480 | 62 s |
| DWD UltraFrame 2+1, 832x480 | 53 s |
| Euler 4 steps 832x480, SDPA attention | 87 s of denoising |
| Same with Veda sparse attention (sageattention-xpu) | 71 s of denoising |

Krea 2 Turbo, 1024x1024, 8 steps: 1.64 s per step.

## Known limits

- No CUDA graphs and no `torch.compile`: compilation is forced off on XPU.
- No pinned RAM (Intel GPUs lack host registration); PyTorch's pinned allocator is slower here.
- The DMAD sampler refuses Veda models (as on NVIDIA).

## Switches

| Variable | Effect |
|---|---|
| `WANGP_XPU_INT8=0` | INT8 layers on the generic path instead of the XMX product |
| `WANGP_XPU_SAGE=1` | large unmasked attention on sageattention-xpu (`WANGP_XPU_SAGE_SKIP` sets its skip threshold) |
| `WANGP_XPU_TRITON=1` | WanGP's elementwise Triton kernels on XPU (off while being measured) |
| `WANGP_XPU_PROFILE=1` | time the parts of each MiniMax H3 transformer step (`2`: every function) |
| `WANGP_XPU_DRIVER_PINNED=1` | PyTorch's pinned allocator instead of pageable copies |
| `WANGP_XPU_IS_CUDA=0` | Intel tensors answer `is_cuda` with False (by default True, so GPU paths that ask it are taken) |

`tools/xpu/gpu_log.sh` logs the GPU's clock, temperatures, fan, power and throttle reasons during a run.
