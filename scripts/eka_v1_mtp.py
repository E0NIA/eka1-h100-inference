"""Eka-V1 MTP draft head for vLLM speculative decoding (speculative method "mtp").

The checkpoint ships one DeepSeek-V3-style MTP depth under ``mtp.layers.0.*`` that the
Eka vLLM patch does not load. HF ``MultiTokenPredictionLayer`` does, per position:

    x = eh_proj(cat(enorm(embed(next_token)), hnorm(h_trunk)))   h_trunk = after final_norm
    x = x + MLA(input_layernorm(x))                               (HF TransformerLayer,
    x = x + latentMoE(pre_mlp_layernorm(x))                        force_moe=True)
    h = final_layernorm(x);  logits = output_layer(h)              (shared with the trunk)

The MLA and MoE blocks are the Eka patch's own trunk classes, so numerics and weight
loading match the trunk exactly. Embedding and lm_head are shared from the target model by
vLLM's proposer (MTP models get both shared).
Installed as vllm/model_executor/models/eka_v1_mtp.py by eka_mtp_bench.py.
"""
from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix

from .eka_v1 import (
    EkaRMSNorm,
    EkaV1AttentionDecoderLayer,
    EkaV1MoEDecoderLayer,
    remap_checkpoint_name,
)


class EkaV1MTPLayer(nn.Module):
    def __init__(self, config, layer_idx: int, vllm_config: VllmConfig, prefix: str) -> None:
        super().__init__()
        hid, eps = config.hidden_size, config.rms_norm_eps
        self.enorm = EkaRMSNorm(hid, eps=eps)
        self.hnorm = EkaRMSNorm(hid, eps=eps)
        self.eh_proj = ReplicatedLinear(2 * hid, hid, bias=False, quant_config=None,
                                        prefix=f"{prefix}.eh_proj")
        common = dict(config=config, layer_idx=layer_idx,
                      model_config=vllm_config.speculative_config.draft_model_config,
                      cache_config=vllm_config.cache_config, quant_config=None)
        self.attn = EkaV1AttentionDecoderLayer(**common, prefix=f"{prefix}.attn")
        self.moe = EkaV1MoEDecoderLayer(**common, prefix=f"{prefix}.moe")
        self.final_layernorm = EkaRMSNorm(hid, eps=eps)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor,
                inputs_embeds: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.enorm(inputs_embeds), self.hnorm(hidden_states)], dim=-1)
        x, _ = self.eh_proj(x)
        h, res = self.attn(positions=positions, hidden_states=x, residual=None)
        h, res = self.moe(positions=positions, hidden_states=h, residual=res)
        return self.final_layernorm(h + res)


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": -1,
                                         "hidden_states": 0, "inputs_embeds": 0})
class EkaV1MultiTokenPredictor(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.mtp_start_layer_idx = config.num_hidden_layers
        n = int(getattr(config, "mtp_num_layers", 1) or 1)
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            EkaV1MTPLayer(config, self.mtp_start_layer_idx + i, vllm_config, f"{prefix}.layers.{i}")
            for i in range(n)])

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor,
                hidden_states: torch.Tensor,
                inputs_embeds: torch.Tensor | None = None) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        # one MTP depth: every draft step reuses it (as vLLM does for 1-layer MTP heads)
        return self.layers[0](positions, hidden_states, inputs_embeds)


class EkaV1MTP(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.model = EkaV1MultiTokenPredictor(vllm_config=vllm_config,
                                              prefix=maybe_prefix(prefix, "mtp"))
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size,
                                      prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor,
                hidden_states: torch.Tensor | None = None, intermediate_tensors=None,
                inputs_embeds: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        assert hidden_states is not None
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        attn_keys = ("input_layernorm", "self_attention")

        def remapped() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if not name.startswith("mtp.layers."):
                    continue                    # trunk weights: already in the target
                idx, _, rest = name[len("mtp.layers."):].partition(".")
                base = f"model.layers.{idx}."
                if rest.startswith("transformer_layer."):
                    sub = rest[len("transformer_layer."):]
                    vname, shard_id = remap_checkpoint_name("model.decoder.layers.0." + sub)
                    group = "attn." if sub.startswith(attn_keys) else "moe."
                    if shard_id is not None:
                        tensor.shard_id = shard_id
                    yield base + group + vname[len("model.layers.0."):], tensor
                else:                           # eh_proj, enorm, hnorm, final_layernorm
                    yield base + rest, tensor

        loaded = AutoWeightsLoader(self).load_weights(remapped())
        # embedding and lm_head are shared from the target after loading
        loaded |= {n for n, _ in self.named_parameters()
                   if n.startswith(("lm_head.", "model.embed_tokens."))}
        return loaded
