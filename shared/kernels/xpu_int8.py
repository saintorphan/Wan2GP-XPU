# INT8 linear layers on Intel GPUs.
"""INT8 x INT8 linear layers for Intel GPUs (Xe2 and later).

The product runs in oneDNN through torch._int_mm, which uses the XMX matrix units (about 300 TOPS on an Arc Pro B70). Triton's
Intel backend does not use XMX, so only the two elementwise steps around the product are Triton kernels: the per-row activation
quantizer and the rescale of the INT32 result to the output dtype. ConvRot weights get the same Hadamard rotation of the
activations as everywhere else in WanGP (shared.qtypes.int8_convrot._rotate_activation)."""
import os

import torch

from shared.xpu import device_patch

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: the layer keeps WanGP's PyTorch path
    triton = tl = None

MIN_ROWS = 32                      # below this the PyTorch path is as fast and torch._int_mm has shape limits
TEMP_BYTES = 1 << 30               # INT32 product kept per chunk of rows
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_announced = False

if triton is not None:
    @triton.jit
    def _quantize_rows(x_ptr, a_ptr, s_ptr, M, K, BM: tl.constexpr, BK: tl.constexpr):
        # a[m, k] = round(x[m, k] / s[m]), s[m] = max |x[m, :]| / 127
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rmask = rm < M
        base = rm[:, None].to(tl.int64) * K
        mx = tl.zeros([BM], dtype=tl.float32)
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            mask = rmask[:, None] & (rk[None, :] < K)
            x = tl.load(x_ptr + base + rk[None, :], mask=mask, other=0.0).to(tl.float32)
            mx = tl.maximum(mx, tl.max(tl.abs(x), axis=1))
        s = tl.maximum(mx, 1e-30) / 127.0
        tl.store(s_ptr + rm, s, mask=rmask)
        inv = 1.0 / s
        for k0 in range(0, K, BK):
            rk = k0 + tl.arange(0, BK)
            mask = rmask[:, None] & (rk[None, :] < K)
            x = tl.load(x_ptr + base + rk[None, :], mask=mask, other=0.0).to(tl.float32)
            q = tl.minimum(tl.maximum(tl.floor(x * inv[:, None] + 0.5), -127.0), 127.0)
            tl.store(a_ptr + base + rk[None, :], q.to(tl.int8), mask=mask)

    @triton.jit
    def _rescale(y_ptr, out_ptr, as_ptr, ws_ptr, M, N, BM: tl.constexpr, BN: tl.constexpr):
        # out[m, n] = y[m, n] * a_scale[m] * w_scale[n], rounded once to the output dtype
        rm = tl.program_id(0) * BM + tl.arange(0, BM)
        rn = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        off = rm[:, None].to(tl.int64) * N + rn[None, :]
        y = tl.load(y_ptr + off, mask=mask, other=0)
        a = tl.load(as_ptr + rm, mask=rm < M, other=0.0)
        w = tl.load(ws_ptr + rn, mask=rn < N, other=0.0)
        o = y.to(tl.float32) * a[:, None] * w[None, :]
        tl.store(out_ptr + off, o.to(out_ptr.dtype.element_ty), mask=mask)


def supported(input, qweight):
    data = getattr(qweight, "_data", None)
    return (device_patch.ACTIVE and triton is not None and os.environ.get("WANGP_XPU_INT8", "1") != "0" and data is not None and data.dtype == torch.int8 and data.ndim == 2
            and input.device.type == "xpu" and data.device == input.device and input.dtype in _DTYPES
            and input.shape[-1] == data.shape[1] and input.numel() // input.shape[-1] >= MIN_ROWS and not torch.is_grad_enabled())


def linear(input, qweight, bias=None, group=0):
    """input (..., K) -> (..., N) with weight qweight._data [N, K] INT8 and qweight._scale [N, 1]. group: ConvRot group size, 0 for none."""
    global _announced
    from shared.qtypes.int8_convrot import _rotate_activation
    w8, k = qweight._data, input.shape[-1]
    n = w8.shape[0]
    x = input.reshape(-1, k)
    if group:
        x = _rotate_activation(x, group)
    m = x.shape[0]
    out = torch.empty((m, n), dtype=input.dtype, device=x.device)
    rows = max(MIN_ROWS, min(m, TEMP_BYTES // (4 * n)))
    for first in range(0, m, rows):  # quantized by chunks: the INT8 copy of a chunk only
        a8, a_scale = quantize(x[first:first + rows])
        product(a8, a_scale, w8, qweight._scale, out[first:first + rows])
        del a8
    if bias is not None:
        out += bias.to(out.dtype)
    if not _announced:
        _announced = True
        print("[INT8] Intel XMX linear (oneDNN INT8 product, Triton quantize and rescale) is being used.")
    return out.reshape(*input.shape[:-1], n)


def quantize(x):
    """Rows of x (m, k) as INT8 with one scale per row."""
    if not x.is_contiguous():
        x = x.contiguous()
    m, k = x.shape
    a8 = torch.empty((m, k), dtype=torch.int8, device=x.device)
    a_scale = torch.empty(m, dtype=torch.float32, device=x.device)
    _quantize_rows[(triton.cdiv(m, 8),)](x, a8, a_scale, m, k, BM=8, BK=256)
    return a8, a_scale


def product(a8, a_scale, w8, w_scale, out):
    """out (m, n) = (a8 * a_scale) @ (w8 * w_scale).T for INT8 a8 (m, k), w8 (n, k); out has contiguous rows."""
    m, n = out.shape
    if not w8.is_contiguous():
        w8 = w8.contiguous()
    if not a8.is_contiguous():
        a8 = a8.contiguous()
    a_scale = a_scale.contiguous()
    ws = w_scale.reshape(-1).to(device=out.device, dtype=torch.float32)
    ws = ws.expand(n).contiguous() if ws.numel() == 1 else ws.contiguous()
    wt = w8.t()
    rows = max(MIN_ROWS, min(m, TEMP_BYTES // (4 * n)))
    for first in range(0, m, rows):
        last = min(m, first + rows)
        if last - first < MIN_ROWS and first:  # torch._int_mm wants more than a few rows: the tail is computed with the rows before it
            first = last - MIN_ROWS
        y = torch._int_mm(a8[first:last], wt)
        _rescale[(triton.cdiv(last - first, 8), triton.cdiv(n, 512))](y, out[first:last], a_scale[first:last], ws, last - first, n, BM=8, BN=512)
        del y
    return out


class _XpuRowProjection:
    """mmgp row projections (offload.linear_rows) of INT8 linears: the input is rotated and quantized once for the projections that share it."""
    @staticmethod
    def supports(module, x):
        qtype = getattr(module, "weight_qtype", None)
        if (qtype is None or qtype.name not in ("qint8", "qint8_convrot") or type(x) is not torch.Tensor or x.shape[0] < MIN_ROWS
                or getattr(module, "activation_qtype", None) is not None or torch.compiler.is_compiling()):
            return False
        if qtype.name == "qint8" and getattr(module, "_router_forward_impl", None) is not None:
            return False
        return supported(x, module.qweight)

    @staticmethod
    def key(module):
        return ("xpu_int8", getattr(module, "_convrot_group_size", 0) if module.weight_qtype.name == "qint8_convrot" else 0)

    @staticmethod
    def prepare(module, x):
        from shared.qtypes.int8_convrot import _rotate_activation
        group = _XpuRowProjection.key(module)[1]
        return (*quantize(_rotate_activation(x, group) if group else x), x.dtype)

    @staticmethod
    def slice_input(prepared, start, stop):
        return prepared[0][start:stop], prepared[1][start:stop], prepared[2]

    rows_into = True

    @staticmethod
    def rows(module, prepared, start, stop, out=None):
        a8, a_scale, dtype = prepared
        weight = module.qweight
        if a8.shape[0] < MIN_ROWS:  # a slice of a few rows
            w = weight._data[start:stop].to(dtype) * (weight._scale if weight._scale.numel() == 1 else weight._scale[start:stop]).to(dtype)
            made = (a8.to(torch.float32) * a_scale[:, None]).to(dtype) @ w.t()
            out = made if out is None else out.copy_(made)
        else:
            if out is None:
                out = torch.empty((a8.shape[0], stop - start), dtype=dtype, device=a8.device)
            product(a8, a_scale, weight._data[start:stop], weight._scale if weight._scale.numel() == 1 else weight._scale[start:stop], out)
        if module.bias is not None:
            out += module.bias[start:stop].to(out.dtype)
        return out


_ROW_PROJECTION = _XpuRowProjection()


def register(offload):
    """Asked before the other INT8 row projections (called after they are registered)."""
    offload.unregister_row_projection(_ROW_PROJECTION)
    if device_patch.ACTIVE:
        offload.register_row_projection(_ROW_PROJECTION)
        _route_quanto()


def _route_quanto():
    """Plain Quanto INT8 linears (mmgp's QLinearQuantoRouter: Krea 2, Flux, Qwen Image...) otherwise dequantize their weight for
    F.linear on every call; on Intel GPUs they take the same XMX product as the ConvRot ones."""
    from mmgp.quant_router import QLinearQuantoRouter
    if getattr(QLinearQuantoRouter, "_xpu_routed", False):
        return
    forward = QLinearQuantoRouter.forward

    def routed(self, input):
        if (getattr(self, "_router_forward_impl", None) is None and getattr(self, "activation_qtype", None) is None
                and getattr(self.weight_qtype, "name", None) == "qint8" and type(input) is torch.Tensor and supported(input, self.qweight)):
            return linear(input, self.qweight, self.bias, 0)
        return forward(self, input)
    QLinearQuantoRouter.forward = routed
    QLinearQuantoRouter._mm_requires_native_linear_forward = True  # with LoRAs: mmgp calls forward(), not F.linear on the weight
    QLinearQuantoRouter._xpu_routed = True
