"""Non-invasive mechanistic interpretability hooks for Fake-Mamba research.

This module avoids rewriting the original training logic. It registers forward
hooks on model components and stores structured tensor snapshots that can later
be serialized, visualized, or compared across Mamba and Transformer baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from torch import nn


TensorDict = Dict[str, torch.Tensor]


@dataclass
class HookRecord:
    module_name: str
    record_type: str
    tensors: TensorDict = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ActivationStore:
    def __init__(self, detach: bool = True, to_cpu: bool = True):
        self.detach = detach
        self.to_cpu = to_cpu
        self.records: List[HookRecord] = []

    def clear(self) -> None:
        self.records.clear()

    def _prepare_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        value = tensor
        if self.detach:
            value = value.detach()
        if self.to_cpu:
            value = value.cpu()
        return value

    def add(
        self,
        module_name: str,
        record_type: str,
        tensors: Optional[TensorDict] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        prepared: TensorDict = {}
        for key, value in (tensors or {}).items():
            if torch.is_tensor(value):
                prepared[key] = self._prepare_tensor(value)
        self.records.append(
            HookRecord(
                module_name=module_name,
                record_type=record_type,
                tensors=prepared,
                metadata=metadata or {},
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "records": [
                {
                    "module_name": record.module_name,
                    "record_type": record.record_type,
                    "metadata": record.metadata,
                    "tensors": {
                        key: {
                            "shape": list(value.shape),
                            "dtype": str(value.dtype),
                        }
                        for key, value in record.tensors.items()
                    },
                }
                for record in self.records
            ]
        }


class InstrumentedMambaCore(nn.Module):
    def __init__(self, module: nn.Module, store: ActivationStore, module_name: str):
        super().__init__()
        self.module = module
        self.store = store
        self.module_name = module_name

    def forward(self, hidden_states: torch.Tensor, inference_params=None):
        from einops import rearrange
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        batch, seqlen, dim = hidden_states.shape
        conv_state, ssm_state = None, None
        if inference_params is not None:
            conv_state, ssm_state = self.module._get_states_from_cache(inference_params, batch)
            if inference_params.seqlen_offset > 0:
                out, _, _ = self.module.step(hidden_states, conv_state, ssm_state)
                return out

        xz = rearrange(
            self.module.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.module.in_proj.bias is not None:
            xz = xz + rearrange(self.module.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        A = -torch.exp(self.module.A_log.float())
        x, z = xz.chunk(2, dim=1)

        if conv_state is not None:
            conv_state.copy_(torch.nn.functional.pad(x, (self.module.d_conv - x.shape[-1], 0)))

        if self.module.use_fast_path and inference_params is None:
            conv1d_weight = rearrange(self.module.conv1d.weight, "d 1 w -> d w")
            x_conv = self.module.act(
                torch.nn.functional.conv1d(
                    x,
                    self.module.conv1d.weight,
                    bias=self.module.conv1d.bias,
                    groups=self.module.d_inner,
                    padding=self.module.d_conv - 1,
                )[..., :seqlen]
            )
            x_dbl = self.module.x_proj(rearrange(x_conv, "b d l -> (b l) d"))
            dt_raw, B, C = torch.split(x_dbl, [self.module.dt_rank, self.module.d_state, self.module.d_state], dim=-1)
            dt_proj = self.module.dt_proj.weight @ dt_raw.t()
            dt_proj = rearrange(dt_proj, "d (b l) -> b d l", l=seqlen)
            B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            dt = torch.nn.functional.softplus(dt_proj + rearrange(self.module.dt_proj.bias.float(), "d -> d 1"))
            y = selective_scan_fn(
                x_conv,
                dt_proj,
                A,
                B,
                C,
                self.module.D.float(),
                z=z,
                delta_bias=self.module.dt_proj.bias.float(),
                delta_softplus=True,
                return_last_state=ssm_state is not None,
            )
            if ssm_state is not None:
                y, last_state = y
                ssm_state.copy_(last_state)
            y = rearrange(y, "b d l -> b l d")
            out = self.module.out_proj(y)
            self.store.add(
                self.module_name,
                "mamba_core",
                tensors={
                    "hidden_states": hidden_states,
                    "x": x_conv,
                    "z": z,
                    "delta_raw": dt_proj,
                    "delta": dt,
                    "B": B,
                    "C": C,
                    "A": A,
                    "output": out,
                },
            )
            return out

        if self.module.conv1d.bias is not None:
            x_conv = self.module.act(self.module.conv1d(x)[..., :seqlen])
        else:
            x_conv = self.module.act(self.module.conv1d(x)[..., :seqlen])

        x_dbl = self.module.x_proj(rearrange(x_conv, "b d l -> (b l) d"))
        dt_raw, B, C = torch.split(x_dbl, [self.module.dt_rank, self.module.d_state, self.module.d_state], dim=-1)
        dt_proj = self.module.dt_proj.weight @ dt_raw.t()
        dt_proj = rearrange(dt_proj, "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        dt = torch.nn.functional.softplus(dt_proj + rearrange(self.module.dt_proj.bias.float(), "d -> d 1"))

        y = selective_scan_fn(
            x_conv,
            dt_proj,
            A,
            B,
            C,
            self.module.D.float(),
            z=z,
            delta_bias=self.module.dt_proj.bias.float(),
            delta_softplus=True,
            return_last_state=ssm_state is not None,
        )
        if ssm_state is not None:
            y, last_state = y
            ssm_state.copy_(last_state)
        y = rearrange(y, "b d l -> b l d")
        out = self.module.out_proj(y)

        self.store.add(
            self.module_name,
            "mamba_core",
            tensors={
                "hidden_states": hidden_states,
                "x": x_conv,
                "z": z,
                "delta_raw": dt_proj,
                "delta": dt,
                "B": B,
                "C": C,
                "A": A,
                "output": out,
            },
        )
        return out


class InstrumentedPNBiMambasEncoder(nn.Module):
    def __init__(self, module: nn.Module, store: ActivationStore, module_name: str):
        super().__init__()
        self.module = module
        self.store = store
        self.module_name = module_name
        self.forward_mamba = InstrumentedMambaCore(module.mamba, store, f"{module_name}.mamba_forward")
        self.backward_mamba = InstrumentedMambaCore(module.mamba, store, f"{module_name}.mamba_backward")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x_norm = self.module.norm1(x)
        mamba_out_forward = self.forward_mamba(x_norm)
        x_flip = torch.flip(x_norm, dims=[1])
        mamba_out_backward = self.backward_mamba(x_flip)
        mamba_out_backward = torch.flip(mamba_out_backward, dims=[1])
        mamba_out = mamba_out_forward + mamba_out_backward
        mamba_out_norm = self.module.norm2(mamba_out)
        ff_out = self.module.feed_forward(mamba_out_norm)
        output = ff_out + residual

        self.store.add(
            self.module_name,
            "mamba_block",
            tensors={
                "input": x,
                "x_norm": x_norm,
                "mamba_forward": mamba_out_forward,
                "mamba_backward": mamba_out_backward,
                "mamba_merged": mamba_out,
                "ff_out": ff_out,
                "output": output,
            },
        )
        return output


class InstrumentedTransformerBlock(nn.Module):
    def __init__(self, module: nn.Module, store: ActivationStore, module_name: str):
        super().__init__()
        self.module = module
        self.store = store
        self.module_name = module_name

    def forward(self, x: torch.Tensor, mask=None) -> torch.Tensor:
        attn_out = self.module.attn(x, mask=mask)
        x_after_attn = attn_out + x
        ff_out = self.module.ff1(x_after_attn)
        x_after_ff = ff_out + x_after_attn
        output = self.module.post_norm(x_after_ff)

        self.store.add(
            self.module_name,
            "transformer_block",
            tensors={
                "input": x,
                "attention_out": attn_out,
                "after_attention_residual": x_after_attn,
                "ff_out": ff_out,
                "output": output,
            },
        )
        return output


class ModelHookSession:
    def __init__(self, model: nn.Module, store: ActivationStore):
        self.model = model
        self.store = store
        self.handles: List[Any] = []
        self.replacements: List[tuple[nn.Module, int, nn.Module]] = []

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

        for parent, index, original in reversed(self.replacements):
            parent.layers[index] = original
        self.replacements.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False



def _replace_encoder_layers(model: nn.Module, store: ActivationStore, session: ModelHookSession) -> None:
    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "layers"):
        return

    for idx, layer in enumerate(encoder.layers):
        module_name = f"encoder.layers.{idx}"
        class_name = layer.__class__.__name__
        if class_name == "PN_BiMambas_Encoder":
            wrapped = InstrumentedPNBiMambasEncoder(layer, store, module_name)
            encoder.layers[idx] = wrapped
            session.replacements.append((encoder.layers, str(idx), layer))
        elif class_name == "TransformerBlock":
            wrapped = InstrumentedTransformerBlock(layer, store, module_name)
            encoder.layers[idx] = wrapped
            session.replacements.append((encoder.layers, str(idx), layer))



def _replace_encoder_layers_safe(model: nn.Module, store: ActivationStore, session: ModelHookSession) -> None:
    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "layers"):
        return

    for idx, layer in enumerate(list(encoder.layers)):
        module_name = f"encoder.layers.{idx}"
        class_name = layer.__class__.__name__
        wrapped = None
        if class_name == "PN_BiMambas_Encoder":
            wrapped = InstrumentedPNBiMambasEncoder(layer, store, module_name)
        elif class_name == "TransformerBlock":
            wrapped = InstrumentedTransformerBlock(layer, store, module_name)
        if wrapped is not None:
            encoder.layers[idx] = wrapped
            session.replacements.append((encoder, "layers", None))



def instrument_model(model: nn.Module, store: Optional[ActivationStore] = None) -> ModelHookSession:
    store = store or ActivationStore()
    session = ModelHookSession(model, store)

    model_name = model.__class__.__name__

    def hook_ssl(_module: nn.Module, inputs: tuple, output: Any) -> None:
        if torch.is_tensor(output):
            tensors = {"ssl_features": output}
        elif isinstance(output, dict) and "x" in output and torch.is_tensor(output["x"]):
            tensors = {"ssl_features": output["x"]}
        else:
            tensors = {}
        store.add(f"{model_name}.ssl_model", "ssl", tensors=tensors)

    def hook_projection(_module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        store.add(f"{model_name}.LL", "projection", tensors={"projected": output})

    def hook_pool(_module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        store.add(f"{model_name}.attention_pool", "pool_logits", tensors={"pool_logits": output})

    def hook_head(_module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        store.add(f"{model_name}.fc5", "logits", tensors={"logits": output})

    if hasattr(model, "ssl_model"):
        if hasattr(model.ssl_model, "model"):
            session.handles.append(model.ssl_model.model.register_forward_hook(hook_ssl))
    if hasattr(model, "LL"):
        session.handles.append(model.LL.register_forward_hook(hook_projection))
    if hasattr(model, "attention_pool"):
        session.handles.append(model.attention_pool.register_forward_hook(hook_pool))
    if hasattr(model, "fc5"):
        session.handles.append(model.fc5.register_forward_hook(hook_head))

    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "layers"):
        replaced = []
        for idx, layer in enumerate(list(encoder.layers)):
            module_name = f"encoder.layers.{idx}"
            class_name = layer.__class__.__name__
            wrapped = None
            if class_name == "PN_BiMambas_Encoder":
                wrapped = InstrumentedPNBiMambasEncoder(layer, store, module_name)
            elif class_name == "TransformerBlock":
                wrapped = InstrumentedTransformerBlock(layer, store, module_name)
            if wrapped is not None:
                encoder.layers[idx] = wrapped
                replaced.append((idx, layer))
        for idx, original in replaced:
            session.replacements.append((encoder, idx, original))

    return session
