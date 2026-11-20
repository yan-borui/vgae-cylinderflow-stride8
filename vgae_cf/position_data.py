"""Calibrate shared physical wavelengths on the official Train meshes."""

from pathlib import Path

import numpy as np

from .data import UVPDataset, prepare
from .io import read_json, write_json
from .portable_lock import DirectoryLock


SCALES_FILE = "position_scales.json"
SCALES_FORMAT = "cylinderflow.train_level3_wavelengths.v1"


def fit_scales(data: UVPDataset) -> dict:
    lengths, channel_spans = [], []
    for index in data.splits["train"]:
        mesh = data.static_graph(index)
        position = mesh.pos_3.numpy().astype(np.float64)
        src, dst = mesh.edge_index_3.numpy()
        # The cached CylinderFlow adjacency is bidirectional and coalesced.
        keep = src < dst
        lengths.append(
            np.linalg.norm(position[dst[keep]] - position[src[keep]], axis=1)
        )
        channel_spans.append(float(np.ptp(mesh.pos[:, 0].numpy().astype(np.float64))))
    edge_lengths = np.concatenate(lengths)
    if (
        not edge_lengths.size
        or not np.isfinite(edge_lengths).all()
        or (edge_lengths <= 0).any()
    ):
        raise ValueError(
            "Train coarse edges must have finite positive physical lengths"
        )
    h3 = float(np.median(edge_lengths))
    span = float(np.median(channel_spans))
    if not np.isfinite(span) or span <= 4 * h3:
        raise ValueError("Train streamwise span must exceed four typical coarse edges")
    return {
        "format": SCALES_FORMAT,
        "graph_identity": data.graph_identity(),
        "trajectory_count": len(channel_spans),
        "undirected_edge_count": int(edge_lengths.size),
        "median_coarse_edge_length": h3,
        "median_streamwise_span": span,
        "wavelengths": np.geomspace(4 * h3, span, num=16).tolist(),
    }


def prepare_position(directory: Path) -> None:
    directory = directory.expanduser().resolve()
    with DirectoryLock(directory / ".position_prepare", wait=True):
        inventory = directory / UVPDataset.inventory_file
        graph_root = directory / UVPDataset.graph_cache
        if not inventory.is_file() or any(
            not (graph_root / f"{index:04d}.pt").is_file() for index in range(1100)
        ):
            prepare(directory, dataset_type=UVPDataset)
        data = UVPDataset(directory)
        if read_json(directory / data.identity_file) != data.identity():
            raise ValueError("prepared UVP data differ from the current dataset")
        scales_file = directory / SCALES_FILE
        if scales_file.exists():
            scales = read_json(scales_file)
            if (
                scales.get("format") != SCALES_FORMAT
                or scales["graph_identity"] != data.graph_identity()
                or scales["trajectory_count"] != len(data.splits["train"])
            ):
                raise ValueError(
                    "cached wavelengths belong to a different graph hierarchy"
                )
        else:
            scales = fit_scales(data)
            write_json(scales_file, scales)
        print(
            f"UVP graphs ready; Train wavelengths: {scales['wavelengths']}", flush=True
        )
