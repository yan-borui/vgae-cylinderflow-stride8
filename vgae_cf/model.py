"""UV VGAE and the representation interface used by a subsequent DiT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from dgn4cfd.graph import Graph
from dgn4cfd.nn.blocks import InteractionNetwork
from dgn4cfd.nn.models import VGAE
from . import UVP_CODEC


@dataclass(frozen=True)
class DecoderContext:
    nodes: tuple
    edges: tuple
    edge_indices: tuple
    batches: tuple


@dataclass(frozen=True)
class Posterior:
    sample: torch.Tensor
    mean: torch.Tensor
    logvar: torch.Tensor
    context: DecoderContext


class UVVGAE(VGAE):
    def encode_latent(self, graph: Graph, normalized_uv: torch.Tensor) -> Posterior:
        if normalized_uv.shape != (graph.pos.size(0), self.in_node_features):
            raise ValueError("input field shape differs from the encoder architecture")
        z, mean, logvar, nodes, edges, indices, batches = super().encode(
            graph, normalized_uv
        )
        return Posterior(
            z,
            mean,
            logvar,
            DecoderContext(
                tuple(nodes),
                tuple(edges),
                tuple(indices),
                tuple(batches),
            ),
        )

    def conditions(self, graph: Graph) -> DecoderContext:
        """Encode static inlet, node type and mesh; no target field is read."""
        values = self.cond_encoder(
            graph,
            torch.cat((graph.glob, graph.omega), dim=1),
            graph.edge_attr,
            graph.edge_index,
        )
        return DecoderContext(*(tuple(item) for item in values))

    def decode_latent(
        self,
        graph: Graph,
        latent: torch.Tensor,
        context: DecoderContext,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if latent.shape != (graph.pos_3.shape[0], self.latent_node_features):
            raise ValueError(
                "latent must have shape [number of level-3 nodes, latent channels]"
            )
        shape = (graph.pos.size(0), self.in_node_features)
        if graph.dirichlet_mask.shape != shape or graph.boundary_values.shape != shape:
            raise ValueError(
                "boundary mask and values must align with the fine-grid field"
            )
        if self.in_node_features == 3 and graph.dirichlet_mask[:, 2].any():
            raise ValueError("CylinderFlow pressure must be predicted on all nodes")
        graph.edge_index, graph.batch = context.edge_indices[-1], context.batches[-1]
        raw = super().decode(
            graph,
            latent,
            list(context.nodes),
            list(context.edges),
            list(context.edge_indices),
            list(context.batches),
        )
        prediction = torch.where(graph.dirichlet_mask, graph.boundary_values, raw)
        return prediction, raw

    def forward(self, graph: Graph) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        posterior = self.encode_latent(graph, graph.field)
        prediction, _ = self.decode_latent(graph, posterior.sample, posterior.context)
        return prediction, posterior.mean, posterior.logvar


def build_model(
    architecture: dict, device: torch.device, *, activation_checkpointing: bool = False
) -> UVVGAE:
    model = UVVGAE(arch=architecture, device=device)
    if activation_checkpointing:
        for module in model.modules():
            if isinstance(module, InteractionNetwork):
                module.activation_checkpointing = True
    return nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)


class UVCodec:
    """Eval-only physical UV <-> unstandardized level-3 latent interface."""

    fields = ("u", "v")
    codec_format = "vgae_cf.codec.v1"

    def __init__(self, artifact: str | Path, device: str | torch.device = "cuda"):
        payload = torch.load(artifact, map_location="cpu", weights_only=True)
        if payload.get("format") != self.codec_format:
            raise ValueError(f"expected an exported {self.codec_format} codec")
        self.metadata = payload["metadata"]
        if self.metadata["fields"] != list(self.fields):
            raise ValueError("codec fields differ from the saved normalization")
        self.device = torch.device(device)
        self.model = build_model(self.metadata["architecture"], self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()
        self.mean = torch.tensor(
            self.metadata["normalization"]["field_mean"],
            device=self.device,
            dtype=torch.float32,
        )
        self.std = torch.tensor(
            self.metadata["normalization"]["field_std"],
            device=self.device,
            dtype=torch.float32,
        )

        if (
            self.mean.shape != (len(self.fields),)
            or self.std.shape != self.mean.shape
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.std).all()
            or not (self.std > 0).all()
        ):
            raise ValueError("invalid saved Train field normalization")

    @torch.inference_mode()
    def encode(self, graph: Graph, physical_uv: torch.Tensor) -> Posterior:
        """Return posterior mean/logvar/sample and reusable static decoder context."""
        graph = graph.clone().to(self.device)
        values = physical_uv.to(device=self.device, dtype=torch.float32)
        if values.shape != (graph.pos.shape[0], len(self.fields)):
            raise ValueError(
                "physical field must match the fine nodes and codec channels"
            )
        return self.model.encode_latent(graph, (values - self.mean) / self.std)

    @torch.inference_mode()
    def decode(
        self,
        graph: Graph,
        latent: torch.Tensor,
        context: DecoderContext | None = None,
    ) -> torch.Tensor:
        """Decode predicted or posterior-mean latents to physical UV."""
        graph = graph.clone().to(self.device)
        if context is None:
            context = self.model.conditions(graph)
        prediction, _ = self.model.decode_latent(
            graph, latent.to(device=self.device, dtype=torch.float32), context
        )
        return prediction * self.std + self.mean


class UVPCodec(UVCodec):
    """Physical UVP codec for the paper weights and both attention variants."""

    fields = ("u", "v", "p")
    codec_format = UVP_CODEC
