"""Image-conditioned routing over retrieved-prefix tokens in frozen GPT-2."""
import math
from types import MethodType
import torch
from torch import nn


class ReferenceRouter(nn.Module):
    def __init__(self, model_dim, feature_dim, layers, rank=64, bound=2.0):
        super().__init__()
        self.model_dim, self.feature_dim = model_dim, feature_dim
        self.rank, self.bound = rank, bound
        self.query_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feature_norm = nn.LayerNorm(feature_dim, elementwise_affine=False)
        self.key_map = nn.Linear(feature_dim, rank, bias=False)
        self.query_maps = nn.ModuleList(nn.Linear(model_dim, rank, bias=False) for _ in range(layers))
        for layer in self.query_maps:
            nn.init.zeros_(layer.weight)
        self.enabled = True
        self._keys = self._mask = self._lengths = self._sequence_lengths = None

    def set_context(self, features, reference_mask, prefix_lengths, sequence_lengths=None):
        assert features.ndim == 3 and reference_mask.shape == features.shape[:2]
        assert prefix_lengths.shape == features.shape[:1]
        self._keys = self.key_map(self.feature_norm(features))
        self._mask = reference_mask.bool()
        self._lengths = prefix_lengths
        self._sequence_lengths = sequence_lengths

    def bias(self, query, key_length, layer):
        if not self.enabled:
            return None
        assert self._keys is not None, 'Set the image-reference context before decoding'
        batch, heads, query_length, head_dim = query.shape
        assert heads * head_dim == self.model_dim
        keys, mask, lengths = self._keys, self._mask, self._lengths
        sequence_lengths = self._sequence_lengths
        if batch != keys.shape[0]:
            assert batch % keys.shape[0] == 0, 'Unexpected beam/context batch mismatch'
            repeats = batch // keys.shape[0]
            keys = keys.repeat_interleave(repeats, dim=0)
            mask = mask.repeat_interleave(repeats, dim=0)
            lengths = lengths.repeat_interleave(repeats, dim=0)
            if sequence_lengths is not None:
                sequence_lengths = sequence_lengths.repeat_interleave(repeats, dim=0)
        assert key_length >= keys.shape[1]
        hidden = query.transpose(1, 2).reshape(batch, query_length, self.model_dim)
        q = self.query_maps[layer](self.query_norm(hidden))
        logits = torch.matmul(q, keys.transpose(1, 2)) / math.sqrt(self.rank)
        # The last prompt position predicts the FIRST caption token.
        positions = torch.arange(key_length-query_length, key_length, device=query.device)
        target_queries = positions[None, :] >= lengths[:, None]-1
        if sequence_lengths is not None:
            target_queries = target_queries & (positions[None, :] < sequence_lengths[:, None])
        routed = self.bound * torch.tanh(logits)
        routed = routed * mask[:, None, :] * target_queries[:, :, None]
        # Already-generated words, template tokens and padding receive no bias.
        return nn.functional.pad(routed, (0, key_length-keys.shape[1]))[:, None, :, :]

    def install(self, model):
        blocks = model.decoder.transformer.h
        assert len(blocks) == len(self.query_maps)
        router = self
        for index, block in enumerate(blocks):
            attention = block.attn
            assert not getattr(attention, '_reference_router_installed', False)
            for name in ('_attn', '_upcast_and_reordered_attn'):
                original = getattr(attention, name)

                def wrapped(attention_self, query, key, value, attention_mask=None, head_mask=None,
                            original=original, index=index):
                    extra = router.bias(query, key.shape[-2], index)
                    if extra is not None:
                        dtype = attention_mask.dtype if attention_mask is not None else query.dtype
                        extra = extra.to(dtype=dtype)
                        attention_mask = extra if attention_mask is None else attention_mask + extra
                    return original(query, key, value, attention_mask, head_mask)

                setattr(attention, name, MethodType(wrapped, attention))
            attention._reference_router_installed = True

    def parameter_count_formula(self):
        return self.feature_dim*self.rank + len(self.query_maps)*self.model_dim*self.rank
