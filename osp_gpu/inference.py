"""Incremental inference for a fixed language model, independent of training state."""
import torch


class CachedDecoder:
    """Score a prompt, then one new token per sequence on each subsequent call.

    Use an eval-mode model with fixed weights and precision for the whole prompt.
    Each decoder owns its cache. No cache tensors enter the model or a checkpoint.
    """

    def __init__(self, model):
        if model.kind != 'lm':
            raise ValueError('cached decoding requires a language model')
        self.model = model
        self.reset()

    def reset(self):
        self.length = 0
        self.batch_size = None
        self._layers = {}

    def append(self, block, key, value):
        """Write rotated keys and unmodified values into fixed-capacity storage."""
        if block not in self._layers:
            batch, heads, _, dim = key.shape
            shape = (batch, heads, self.model.config['block_size'], dim)
            self._layers[block] = (key.new_empty(shape), value.new_empty(shape))
        keys, values = self._layers[block]
        if keys.dtype != key.dtype or keys.device != key.device:
            raise ValueError('reset the decoder after changing precision or device')
        end = self.length + key.shape[2]
        keys[:, :, self.length:end].copy_(key)
        values[:, :, self.length:end].copy_(value)
        return keys[:, :, :end], values[:, :, :end]

    @torch.inference_mode()
    def __call__(self, tokens):
        """Return [batch, vocab] next-token logits without projecting the prefix."""
        if self.model.training:
            raise ValueError('call model.eval() before cached decoding')
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError('expected a nonempty [batch, time] token tensor')
        if self.length and tokens.shape != (self.batch_size, 1):
            raise ValueError('pass one new token per sequence or reset for a new prompt')
        hidden = self.model.forward_features(tokens, cache=self)
        logits = self.model.head(hidden[:, -1, :])
        self.batch_size = tokens.shape[0]
        self.length += tokens.shape[1]
        return logits
