"""Tiled linear cross-entropy for a bias-free BF16 language model.

Project bounded token chunks with cuBLAS. A Triton program per token computes
the NLL. Training reuses the scores for their gradient and computes both matrix
gradients immediately. The parallel monitor skips all gradient work.
"""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


CHUNK_TOKENS = 16384


@triton.jit
def _loss_grad(scores, labels, losses, n_tokens, vocab: tl.constexpr, block: tl.constexpr,
               write_gradient: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    ptr = scores + row * vocab + cols
    valid = cols < vocab
    z = tl.load(ptr, mask=valid, other=-float("inf")).to(tl.float32)
    label = tl.load(labels + row)
    maximum = tl.max(z, 0)
    numerator = tl.exp(z - maximum)
    denominator = tl.sum(numerator, 0)
    target = tl.sum(tl.where(cols == label, z, 0.), 0)
    nll = (maximum - target) + tl.log(denominator)
    # Invalid packed IDs must fail the worker's finite-loss check before AdamW.
    tl.store(losses + row, tl.where((label >= 0) & (label < vocab), nll, float("nan")))
    if write_gradient:
        grad = (numerator / denominator - (cols == label).to(tl.float32)) / n_tokens
        tl.store(ptr, grad, mask=valid)


@torch.no_grad()
def monitor_nll_sum(hidden, weight, targets):
    """Bound the score buffer and skip both score and parameter gradients."""
    x = hidden.flatten(0, 1)
    labels = targets.reshape(-1).contiguous()
    vocab = weight.size(0)
    losses = x.new_empty(len(x), dtype=torch.float32)
    for start in range(0, len(x), CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        scores = torch.nn.functional.linear(x[rows], weight)
        _loss_grad[(len(scores),)](scores, labels[rows], losses[rows], len(x), vocab,
                                  triton.next_power_of_2(vocab), False, num_warps=8)
        del scores
    return losses.sum(dtype=torch.float64)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.bfloat16)
    def forward(ctx, x, weight, targets):
        tokens, width = x.shape
        vocab = weight.size(0)
        losses = x.new_empty(tokens, dtype=torch.float32)
        dx = torch.empty_like(x)
        dw = torch.empty_like(weight, dtype=torch.float32)
        for start in range(0, tokens, CHUNK_TOKENS):
            rows = slice(start, start + CHUNK_TOKENS)
            h = x[rows]
            scores = h @ weight.T
            _loss_grad[(len(h),)](scores, targets[rows], losses[rows], tokens, vocab,
                                 triton.next_power_of_2(vocab), True, num_warps=8)
            torch.mm(scores, weight, out=dx[rows])
            torch.addmm(dw, scores.T, h, beta=int(start != 0), out_dtype=torch.float32, out=dw)
            del scores
        ctx.save_for_backward(dx, dw)
        return losses.mean()

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        return dx.float() * scale, dw * scale, None


def fused_linear_ce(hidden, weight, targets):
    """The data stream has shifted labels already. No padding or ignored targets."""
    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda') != torch.bfloat16:
        raise ValueError('fused linear cross-entropy requires BF16 CUDA autocast')
    if not 0 < weight.size(0) <= 32768 or targets.shape != hidden.shape[:-1]:
        raise ValueError('expected a vocabulary up to 32768 and one target per token')
    return _LinearCE.apply(hidden.reshape(-1, hidden.shape[-1]), weight, targets.reshape(-1).contiguous())
