"""Intel GPU (XPU) support for WanGP.

Import early, before mmgp. torch.cuda is served by torch.xpu and "cuda" devices are redirected to "xpu", so model code that
asks "is there a GPU?" gets yes. torch.version.hip is set to a marker: WanGP already treats ROCm as "torch.cuda without NVIDIA's
driver", so every NVIDIA-native path (CUDA graphs, the VMM allocator, mapped RAM, direct libcuda calls, NVML) stays off, also on
machines that have an NVIDIA driver too, and portable Triton paths are chosen instead of CUDA-only libraries.
"""
import os
import sys


ACTIVE = False     # True once apply_xpu_patch() has run: the way to ask "is this the Intel path?"


def is_xpu_build():
    """A PyTorch built for Intel GPUs (no CUDA in it) that sees an Intel GPU. Still True once the patch has run, though it sets
    torch.version.hip: an app that applies the patch before importing wgp keeps wgp's XPU branches."""
    if ACTIVE:
        return True
    import torch
    return torch.version.cuda is None and getattr(torch.version, "hip", None) is None and hasattr(torch, "xpu") and torch.xpu.is_available()


class _NoGraph:
    def __init__(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def replay(self, *a, **kw): pass
    def capture_begin(self, *a, **kw): pass
    def capture_end(self, *a, **kw): pass
    def reset(self): pass


class _NoContext:
    def __init__(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _to_xpu(val):
    import torch
    if isinstance(val, str) and val.startswith("cuda"):
        return "xpu" + val[4:]
    if isinstance(val, torch.device) and val.type == "cuda":
        return torch.device("xpu", val.index) if val.index is not None else torch.device("xpu")
    return val


def apply_xpu_patch():
    import torch
    xpu, cuda = torch.xpu, torch.cuda
    props = xpu.get_device_properties(0)

    class _Props:
        name = props.name
        total_memory = props.total_memory
        major, minor = 8, 0            # bf16 yes; keeps NVIDIA-only FP8 paths (sm89+) off
        multi_processor_count = getattr(props, "gpu_subslice_count", 0) or getattr(props, "max_compute_units", 0)
        shared_memory_per_block = shared_memory_per_block_optin = getattr(props, "local_mem_size", 65536)
        warp_size = 32
        gcnArchName = "xpu-bmg"        # read by ROCm-only checks
        uuid = getattr(props, "uuid", None)
        is_integrated = bool(getattr(props, "is_integrated_gpu", False))
        L2_cache_size = getattr(props, "last_level_cache_size", 0)
        pci_domain_id = pci_bus_id = pci_device_id = 0

        def __getattr__(self, name):           # anything else: the XPU property of that name, if any
            return getattr(props, name)

    if not hasattr(torch.jit, "script"):
        # the XPU wheels (torch 2.16) dropped TorchScript; SAM3 (Magic Mask), Depth Anything 3 and HeartMula still decorate
        # helpers with it: run them as plain Python (same results, no JIT)
        torch.jit.script = lambda obj=None, *a, **k: obj if obj is not None else (lambda f: f)
    sys.modules["pynvml"] = None       # NVML would describe the NVIDIA card of the same machine, if any
    __import__("os").environ.setdefault("TRITON_DEFAULT_BACKEND", "intel")   # torch.cuda.is_available() also wakes Triton's NVIDIA driver
    if __import__("os").environ.get("WANGP_XPU_IS_CUDA", "1") != "0":
        # WanGP's kernels ask tensor.is_cuda before taking a GPU path: Intel tensors answer yes
        torch.Tensor.is_cuda = property(lambda self: self.device.type in ("cuda", "xpu"))

    global ACTIVE
    ACTIVE = True
    torch.version.hip = "0.0"         # WanGP's "not NVIDIA" switch (see the module docstring); PyTorch parses it as a version
    cuda.is_available = lambda: True
    # cuda._is_compiled stays False: PyTorch's own internals (dynamo, inductor) use it to look for CUDA's C bindings
    cuda.is_initialized = lambda: True
    cuda._lazy_init = lambda: None
    cuda.device_count = lambda: 1
    cuda.current_device = lambda: 0
    cuda.set_device = lambda device=None: None
    cuda.device = _NoContext
    cuda.get_device_properties = lambda device=None: _Props()
    cuda.get_device_name = lambda device=None: props.name
    cuda.get_device_capability = lambda device=None: (_Props.major, _Props.minor)
    cuda.is_bf16_supported = lambda *a, **kw: True
    cuda.synchronize = lambda device=None: xpu.synchronize()
    cuda.empty_cache = xpu.empty_cache
    cuda.ipc_collect = lambda: None
    cuda.mem_get_info = lambda device=None: xpu.mem_get_info()
    cuda.memory_allocated = lambda device=None: xpu.memory_allocated()
    cuda.memory_reserved = lambda device=None: xpu.memory_reserved()
    cuda.max_memory_allocated = lambda device=None: xpu.max_memory_allocated()
    cuda.max_memory_reserved = lambda device=None: xpu.max_memory_reserved()
    cuda.reset_peak_memory_stats = lambda device=None: xpu.reset_peak_memory_stats()
    cuda.memory_stats = lambda device=None: xpu.memory_stats()
    cuda.manual_seed = lambda seed: xpu.manual_seed(int(seed))
    cuda.manual_seed_all = lambda seed: xpu.manual_seed_all(int(seed))
    cuda.Stream, cuda.Event = xpu.Stream, xpu.Event
    if not hasattr(xpu.Stream, "cuda_stream"):
        # mmgp tells streams apart by their handle (runtime._BlockQueue, WanGP 24): an Intel stream's is its SYCL queue
        xpu.Stream.cuda_stream = property(lambda self: self.sycl_queue)
    cuda.current_stream = lambda device=None: xpu.current_stream()
    cuda.default_stream = lambda device=None: xpu.current_stream()
    cuda.stream = xpu.stream
    cuda.is_current_stream_capturing = lambda: False
    cuda.graph = _NoGraph
    cuda.CUDAGraph = _NoGraph
    cuda.graph_pool_handle = lambda: None

    class _NoCudart:
        """Host-memory registration is CUDA only: report it as unsupported, so mmgp uses unpinned buffers."""
        cudaErrorNotSupported = 801

        def cudaHostRegister(self, *a):
            return self.cudaErrorNotSupported

        def cudaHostUnregister(self, *a):
            return 0

        def cudaGetErrorString(self, error):
            return "operation not supported on an Intel GPU"
    _cudart = _NoCudart()
    cuda.cudart = lambda: _cudart

    orig_autocast = torch.autocast

    def autocast(device_type=None, *args, **kwargs):
        if kwargs.get("device_type") == "cuda":
            kwargs["device_type"] = "xpu"
        if device_type in (None, "cuda") and "device_type" not in kwargs:
            device_type = "xpu"
        return orig_autocast(device_type, *args, **kwargs) if device_type is not None else orig_autocast(*args, **kwargs)
    torch.autocast = autocast
    torch.amp.autocast = autocast
    try:
        import torch.cuda.amp as cuda_amp
        cuda_amp.autocast = lambda *a, **kw: autocast("xpu", *a, **kw)
    except Exception:
        pass

    torch.Tensor.cuda = lambda self, device=None, *a, **kw: self.to("xpu")
    torch.nn.Module.cuda = lambda self, device=None: self.to("xpu")

    orig_tensor_to, orig_module_to = torch.Tensor.to, torch.nn.Module.to

    def tensor_to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _to_xpu(kwargs["device"])
        return orig_tensor_to(self, *[_to_xpu(a) for a in args], **kwargs)

    def module_to(self, *args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = _to_xpu(kwargs["device"])
        return orig_module_to(self, *[_to_xpu(a) for a in args], **kwargs)
    torch.Tensor.to, torch.nn.Module.to = tensor_to, module_to

    orig_load = torch.load

    def load(*args, **kwargs):
        ml = kwargs.get("map_location")
        if isinstance(ml, dict):
            kwargs["map_location"] = {k: _to_xpu(v) for k, v in ml.items()}
        elif ml is not None:
            kwargs["map_location"] = _to_xpu(ml)
        return orig_load(*args, **kwargs)
    torch.load = load

    Gen = torch.Generator

    class Generator(Gen):
        def __new__(cls, device="cpu"):
            return super().__new__(cls, device=_to_xpu(device) or "cpu")
    torch.Generator = Generator

    # torch.device(...) as a context manager and torch.set_default_device() recognise PyTorch's own creation functions
    # from a cached set: build it before wrapping them, or default devices (init_empty_weights' "meta") stop applying
    from torch.utils import _device as torch_device_utils
    torch_device_utils._device_constructors()

    # pinned RAM: mmgp locks normal RAM in place with cudaHostRegister, which Intel GPUs lack (the locks are refused, pageable copies used).
    # WANGP_XPU_DRIVER_PINNED=1 takes PyTorch's pinned allocator instead: slower here (Krea 2 Turbo 2.16 against 1.45 s/it), and mmgp's
    # cached-block bookkeeping fails with it (KeyError in _reads_drive), so off by default.
    from mmgp import pinned
    pinned.LOCKS_RAM = os.environ.get("WANGP_XPU_DRIVER_PINNED", "0") == "0"
    pinned.PROBE_NEEDS_LOCK = False

    # a default device of "cuda" (mmgp's torch.set_default_device when it loads a pipeline, or "with torch.device('cuda'):") is the Intel GPU
    context_init = torch_device_utils.DeviceContext.__init__

    def device_context_init(self, device):
        context_init(self, _to_xpu(device))
    torch_device_utils.DeviceContext.__init__ = device_context_init

    def wrap_creation(fn):
        def created(*args, **kwargs):
            if "device" in kwargs:
                kwargs["device"] = _to_xpu(kwargs["device"])
            return fn(*args, **kwargs)
        return created
    for name in ("zeros", "ones", "empty", "full", "rand", "randn", "randint", "randperm", "arange", "linspace",
                 "logspace", "eye", "tensor", "as_tensor", "empty_strided", "scalar_tensor", "zeros_like",
                 "ones_like", "empty_like", "full_like", "rand_like", "randn_like", "randint_like", "normal"):
        if hasattr(torch, name):
            setattr(torch, name, wrap_creation(getattr(torch, name)))

    print(f"[XPU] {props.name}, {props.total_memory / 1024**3:.0f} GB, torch {torch.__version__}: torch.cuda served by torch.xpu")
    return True


def patch_mmgp(offload):
    """mmgp empties the device cache only when torch.cuda is available: do the same for the Intel GPU."""
    import torch
    flush = offload.flush_torch_caches

    def flush_torch_caches(*a, **kw):
        result = flush(*a, **kw)
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        return result
    offload.flush_torch_caches = flush_torch_caches
    if __import__("os").environ.get("WANGP_XPU_PROFILE"):
        _enable_profile()
    if __import__("os").environ.get("WANGP_XPU_SAGE") == "1":
        _enable_sage()


def _enable_sage():
    """WANGP_XPU_SAGE=1: large unmasked attention runs on sageattention-xpu's XMX kernel (INT8 scores, FP16 values);
    WANGP_XPU_SAGE_SKIP sets its skip threshold (for example -5), unset means every key is used."""
    import os
    import torch.nn.functional as F
    from sageattention_xpu import sycl as sage
    skip = os.environ.get("WANGP_XPU_SAGE_SKIP")
    skip = float(skip) if skip else None
    sdpa = F.scaled_dot_product_attention

    def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if attn_mask is None and not is_causal and not dropout_p and query.dim() == 4 and query.shape[-2] >= 1024 and sage.supported(query, key, value):
            return sage.attention(query, key, value, scale=scale, skip=skip)
        return sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
    F.scaled_dot_product_attention = scaled_dot_product_attention
    print("[xpu] attention: sageattention-xpu XMX kernel" + (f", skip {skip}" if skip is not None else ""))


def _enable_profile():
    """WANGP_XPU_PROFILE=1: time the parts of a MiniMax H3 transformer step (synchronised, so each part's time is its own) and
    count the attention implementations that run. Prints a table at exit. Slows the run slightly; never on by default."""
    import atexit, collections, functools, os, sys, time
    import torch
    acc, stack, wrapped = collections.defaultdict(lambda: [0.0, 0]), [], []
    watch = {"DiTBlock", "ControlBlock", "Attention", "MLP", "FinalLayer", "InputPreparation", "TokenRefiner", "MiniMaxH3Model"}

    def timed(name, fn):
        @functools.wraps(fn)
        def run(*a, **kw):
            torch.xpu.synchronize(); t = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                torch.xpu.synchronize(); e = acc[name]; e[0] += time.perf_counter() - t; e[1] += 1
        return run

    def wrap_once():
        m = sys.modules.get("models.minimax_h3.transformer")
        if m is None or wrapped:
            return
        wrapped.append(True)
        m.pay_attention = timed("  attention core (pay_attention)", m.pay_attention)
        for cls, meth in (("Attention", "_norm_rope_"), ("Attention", "_out_projection")):
            c = getattr(m, cls, None)
            if c is not None and hasattr(c, meth):
                setattr(c, meth, timed(f"  {cls}.{meth}", getattr(c, meth)))
        import torch.nn.functional as F
        F.scaled_dot_product_attention = timed("    F.scaled_dot_product_attention", F.scaled_dot_product_attention)
        xi = sys.modules.get("shared.kernels.xpu_int8")
        if xi is not None:
            inner = xi.linear

            def xmx_linear(input, qweight, bias=None, group=0):
                return timed(f"    xpu_int8.linear -> {qweight._data.shape[0]} outputs", inner)(input, qweight, bias, group)
            xi.linear = xmx_linear
        off = sys.modules.get("mmgp.offload")
        for n in ("linear_rows", "prepare_linear_input"):
            if off is not None and hasattr(off, n):
                setattr(off, n, timed(f"    offload.{n}", getattr(off, n)))
        kit = sys.modules.get("shared.attention_kit")
        if kit is not None and hasattr(kit, "joint_qkv_attention"):
            kit.joint_qkv_attention = timed("  attention_kit.joint_qkv_attention", kit.joint_qkv_attention)
        if os.environ.get("WANGP_XPU_PROFILE") == "2":  # every function of the modules a block runs through
            import types
            for modname in ("models.minimax_h3.transformer", "shared.kernels.ops", "shared.kernels.vae_ops", "shared.attention_kit", "shared.attention"):
                mod = sys.modules.get(modname)
                if mod is None:
                    continue
                short = modname.rsplit(".", 1)[1]
                for n, f in list(vars(mod).items()):
                    if isinstance(f, types.FunctionType) and f.__module__ == modname and not hasattr(f, "__wrapped__") and not n.startswith("__"):
                        setattr(mod, n, timed(f"      {short}.{n}", f))
                if modname.endswith("transformer"):
                    for cname in ("Attention", "MLP", "AdalnProj"):
                        c = getattr(mod, cname, None)
                        for n, f in list(vars(c).items()) if c is not None else ():
                            if isinstance(f, types.FunctionType) and n not in ("forward", "__init__") and not hasattr(f, "__wrapped__"):
                                setattr(c, n, timed(f"      {cname}.{n}", f))
        for modname, names in (("shared.sol_core", ("attention", "sol_attention", "staged_attention", "sol3_attention")),
                               ("shared.sparge_core", ("attention",)), ("shared.attention", ("_constrained_attention",))):
            mod = sys.modules.get(modname)
            for n in names:
                if mod is not None and callable(getattr(mod, n, None)):
                    setattr(mod, n, timed(f"    {modname}.{n}", getattr(mod, n)))

    def pre(mod, args):
        n = type(mod).__name__
        if n in watch and type(mod).__module__.startswith("models.minimax_h3"):
            wrap_once()
            torch.xpu.synchronize(); stack.append((id(mod), n, time.perf_counter()))

    def post(mod, args, out):
        if stack and stack[-1][0] == id(mod):
            torch.xpu.synchronize(); _, n, t = stack.pop(); e = acc[n]; e[0] += time.perf_counter() - t; e[1] += 1

    torch.nn.modules.module.register_module_forward_pre_hook(pre)
    torch.nn.modules.module.register_module_forward_hook(post)

    def report():
        print("\n[XPU profile] seconds (inclusive) | calls | part", file=sys.stderr)
        for name, (sec, calls) in sorted(acc.items(), key=lambda kv: -kv[1][0]):
            print(f"[XPU profile] {sec:9.1f} | {calls:6d} | {name}", file=sys.stderr)
    atexit.register(report)
