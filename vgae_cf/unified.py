"""Four-rank unified UVP training, selection and native export."""

import argparse
import copy
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import time

import torch
from torch.nn.parallel import DistributedDataParallel

from . import CHECKPOINT_FORMAT, PROTOCOL
from .data import Dataset, monitor_indices
from .distributed import Context, restore_rng, seed_everything
from .evaluate import evaluate
from .io import read_json, source_identity, write_json
from .model import UVPCodec, build_model
from .train import atomic_checkpoint, export_codec, save_state, train_epoch


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def link(source, target):
    if target.exists() and target.samefile(source):
        return
    temp = target.with_suffix(".link")
    temp.unlink(missing_ok=True)
    os.link(source, temp)
    temp.replace(target)


def schedule(state: dict, epoch: int, loss: float) -> None:
    if epoch == 40:
        state["plateau"] = dict(
            reference_loss=loss, reference_epoch=40, bad_evaluations=0, lr_drops=[]
        )
        return
    plateau = state["plateau"]
    if loss <= plateau["reference_loss"] * 0.995:
        plateau.update(reference_loss=loss, reference_epoch=epoch, bad_evaluations=0)
        return
    plateau["bad_evaluations"] += 1
    if plateau["bad_evaluations"] < 4:
        return
    if state["base_lr"] > 1e-6 + 1e-12:
        state["base_lr"] = max(1e-6, state["base_lr"] * 0.5)
        plateau["bad_evaluations"] = 0
        plateau["lr_drops"].append(
            dict(
                epoch=epoch,
                new_base_lr=state["base_lr"],
                ema_loss=loss,
                reference_loss=plateau["reference_loss"],
            )
        )
        print(timestamp(), "LR drop", plateau["lr_drops"][-1])
    else:
        state.update(stopped=True, stop_reason="converged_ema_plateau_at_min_lr")


def specification() -> dict:
    config = dict(id="w512_d4-4-2_c4", width=512, depths=[4, 4, 2], latent=4)
    architecture = dict(
        in_node_features=3,
        cond_node_features=4,
        cond_edge_features=2,
        latent_node_features=4,
        depths=[4, 4, 2],
        fnns_depth=2,
        fnns_width=512,
        aggr="sum",
        dropout=0.1,
        norm_latents=False,
        eye_residual=True,
        cond_norm="layernorm",
        cond_scale_init=0.1,
        logvar_clamp=[-10.0, 4.0],
        logvar_init_bias=-4.0,
        coarse_attention=dict(mode="plain", heads=8, wavelengths=list(range(1, 17))),
    )
    recipe = dict(
        world_size=4,
        microbatch=4,
        accumulation=1,
        precision="fp32",
        tf32=False,
        activation_checkpointing=True,
        optimizer="Adam",
        learning_rate=1e-4,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=0.0,
        clip_norm=1.0,
        kl_weight=1e-6,
        validation_every=10,
        scheduler="adaptive_ema_plateau_A",
        minimum_lr=1e-6,
        maximum_epochs=2000,
        patience=4,
        lr_factor=0.5,
        warmup_epochs=5,
        cond_lr_mult_after_30=3,
        ema_decay_per_step=0.995,
        selection="validation100_uvp_total_loss_raw_or_ema",
    )
    return dict(
        config=config,
        config_id=config["id"],
        protocol=PROTOCOL,
        seed=0,
        architecture=architecture,
        recipe=recipe,
    )


def publish(root, model, data, meta, state, device):
    chosen = state["selection"]
    if not state["stopped"] or set(state["best"]) != {"raw", "ema"}:
        raise ValueError("Export requires a completed run")
    for kind, best in state["best"].items():
        expected = min(
            (obs[kind]["uvp_total_loss"], obs["epoch"])
            for obs in state["evaluations"]
            if obs["epoch"] >= 30 and kind in obs
        )
        if expected != (best["best_total_loss"], best["best_epoch"]):
            raise ValueError("Best checkpoint differs from Validation100 history")
    if chosen != min(state["best"].values(), key=lambda item: item["best_total_loss"]):
        raise ValueError("Selection mismatch")
    for kind, best in state["best"].items():
        source = root / best["best_checkpoint"]
        link(source, root / f"best_{kind}.pt")
        result = read_json(root / best["best_evaluation"] / "summary.json")
        if (
            sorted(r["trajectory"] for r in result["trajectories"])
            != sorted(data.splits["validation"])
            or any(r["frames"] != 64 for r in result["trajectories"])
            or result["metrics"]["uvp_total_loss"] != best["best_total_loss"]
        ):
            raise ValueError("Incomplete or mismatched Validation100")
        if kind != chosen["kind"]:
            write_json(
                root / "alternate.json",
                dict(result, selection=best, validation100=result["metrics"]),
            )
        else:
            validation = result
    link(root / chosen["best_checkpoint"], root / "best.pt")
    saved = torch.load(
        root / "best.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if saved["metadata"] != meta or saved["state"]["selection"] != chosen:
        raise ValueError("Selected weights do not match the run")
    model.load_state_dict(saved["model"])
    model.eval()
    write_json(
        root / "endpoint.json",
        dict(epoch=state["epoch"], selection=chosen, reason=state["stop_reason"]),
    )
    with (root / "validation_curve.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "weights", "val100_loss", "uv_relative_rmse"])
        for obs in state["evaluations"]:
            for kind in ("raw", "ema"):
                if kind in obs:
                    writer.writerow(
                        [
                            obs["epoch"],
                            kind,
                            obs[kind]["uvp_total_loss"],
                            obs[kind]["area_uv_relative_rmse"],
                        ]
                    )
    dest = root / "export"
    if not (dest / "codec_metadata.json").exists():
        export_codec(dest, model, meta, chosen)
    codec = UVPCodec(dest / "codec.pt", device=device)
    dit = torch.load(
        dest / "dit_autoencoder.pt", map_location="cpu", weights_only=True, mmap=True
    )
    native_weights = codec.model.state_dict()
    if (
        read_json(dest / "codec_metadata.json") != codec.metadata
        or codec.metadata["checkpoint_selection"] != chosen
        or dit["metadata"] != codec.metadata
        or dit["arch"] != meta["spec"]["architecture"]
        or dit["representation_id"] != codec.metadata["representation_id"]
        or any(
            not torch.equal(t, dit["weights"][n])
            or not torch.equal(t, native_weights[n].cpu())
            for n, t in saved["model"].items()
        )
    ):
        raise ValueError("Export differs from selected checkpoint")
    case = data.splits["validation"][0]
    graph = data.static_graph(case)
    field = torch.from_numpy(data.read_uvp(case, 1, 2)[0]).to(device)
    with torch.inference_mode():
        posterior = codec.encode(graph, field)
        decoded = codec.decode(graph, posterior.mean, posterior.context)
        independent = codec.decode(graph, posterior.mean)
        repeated = codec.encode(graph, decoded).mean
    if (
        posterior.mean.shape != (len(graph.pos_3), 4)
        or decoded.shape != field.shape
        or repeated.shape != posterior.mean.shape
        or decoded.shape[-1] != 3
        or not all(torch.isfinite(t).all() for t in (posterior.mean, decoded, repeated))
        or ((independent - decoded) / codec.std).abs().max() > 1e-4
    ):
        raise ValueError("Native UVPCodec round trip failed")
    write_json(
        dest / "native_acceptance.json",
        dict(
            strict_uvp=True,
            weights=chosen["kind"],
            selected_epoch=chosen["best_epoch"],
            representation_id=codec.metadata["representation_id"],
            trajectory=case,
            stored_frame=1,
            physical_shape=list(decoded.shape),
            latent_shape=list(posterior.mean.shape),
            validation100=validation["metrics"],
            frame_comparison=validation["frame_comparison"],
        ),
    )
    write_json(
        root / "best.json",
        dict(
            checkpoint="best.pt",
            epoch=chosen["best_epoch"],
            validation100_uvp_total_loss=chosen["best_total_loss"],
            kind=chosen["kind"],
        ),
    )


def run(args: argparse.Namespace, ctx: Context) -> None:
    root = args.output
    latest = root / "latest.pt"
    spec = specification()
    if args.action == "train":
        env = ctx.environment()
        ctx.primary_call(lambda: write_json(root / "environment.json", env))
        ctx.primary_call(lambda: write_json(root / "config.json", spec))
    else:
        env = ctx.verify_environment(root / "environment.json")
    data = Dataset(args.data)
    size = len(data.splits["train"])
    steps = math.ceil(size / 16)
    if (
        ctx.world != 4
        or size not in (782, 1000)
        or len(data.splits["validation"]) != 100
    ):
        raise ValueError("Unexpected population or world size")
    source = source_identity()
    meta = dict(
        environment=env, data=data.identity(), spec=spec, source=source, mode="formal"
    )
    state = dict(
        epoch=0,
        optimizer_steps=0,
        exposures=0,
        history=[],
        evaluations=[],
        best={},
        selection={"best_checkpoint": None},
        started=timestamp(),
        high_kl=0,
        ema_active=False,
        base_lr=1e-4,
        plateau=None,
        stopped=False,
        stop_reason=None,
    )
    seed_everything(0)
    model = build_model(spec["architecture"], ctx.device, activation_checkpointing=True)
    if any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
        for m in model.modules()
    ):
        raise ValueError("Unexpected BatchNorm running statistics")
    scales = model.node_decoder.cond_scales
    raw_params = list(model.parameters())
    backbone = [p for p in raw_params if p is not scales]
    if (
        scales.shape != (3,)
        or set(backbone) & {scales}
        or set(backbone) | {scales} != set(raw_params)
    ):
        raise ValueError("Invalid optimizer partition")
    optimizer = torch.optim.Adam(
        [
            dict(params=backbone, name="backbone"),
            dict(params=[scales], name="cond_scales"),
        ],
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    shadow = list(ema.parameters())
    ddp = DistributedDataParallel(
        model, device_ids=[ctx.local_rank], broadcast_buffers=False
    )
    seed_everything(ctx.rank)
    if args.action != "train":
        saved = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
        state = saved["state"]
        epoch = state["epoch"]
        groups = saved["optimizer"]["param_groups"]
        last = state["history"][-1]
        if (
            saved["format"] != CHECKPOINT_FORMAT
            or saved["metadata"] != meta
            or read_json(root / "config.json") != spec
            or saved["data_cursor"]["next_epoch"] != epoch + 1
            or saved["data_cursor"]["next_batch"] != 0
            or len(saved["rank_states"]) != 4
            or len(state["history"]) != epoch
            or state["optimizer_steps"] != epoch * steps
            or state["exposures"] != epoch * size
            or state["ema_active"] != (epoch >= 30)
            or state["high_kl"] >= 3
            or (state["plateau"] is not None) != (epoch >= 40)
            or [r["epoch"] for r in state["evaluations"]]
            != list(range(10, epoch + 1, 10))
            or [g["name"] for g in groups] != ["backbone", "cond_scales"]
            or [g["lr"] for g in groups] != [last["base_lr"], last["cond_scales_lr"]]
            or last["epoch"] != epoch
            or not 1e-6 <= state["base_lr"] <= 1e-4
            or state["stopped"] != (state["stop_reason"] is not None)
            or any(
                not (root / best["best_checkpoint"]).is_file()
                for best in state["best"].values()
            )
        ):
            raise ValueError("Incompatible resume or tripped KL guard")
        model.load_state_dict(saved["model"])
        local = saved["rank_states"][ctx.rank]
        for name, buf in model.named_buffers():
            buf.copy_(local["buffers"][name])
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(state.pop("ema"))
        restore_rng(local["rng"], ctx.device)
        del saved
        if args.action == "export" and not state["stopped"]:
            raise ValueError("Run has not stopped")

    @torch.no_grad()
    def update(*unused):
        scales.clamp_(min=0.0)
        if state["ema_active"]:
            torch._foreach_lerp_(shadow, raw_params, 0.005)

    optimizer.register_step_post_hook(update)
    ids = dict(
        train=monitor_indices(data.splits["train"], 24),
        validation=data.splits["validation"],
    )
    runtime = copy.deepcopy(spec)
    for epoch in range(state["epoch"] + 1, 2001):
        if state["stopped"]:
            break
        start = time.monotonic()
        lr = 1e-4 * epoch / 5 if epoch <= 5 else state["base_lr"]
        cond_lr = lr * (3.0 if epoch > 30 else 1.0)
        noise = min(1.0, max(0.0, (epoch - 15) / 15.0))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.param_groups[1]["lr"] = cond_lr
        model.node_encoder.noise_scale = noise
        runtime["recipe"]["kl_weight"] = 1e-6 * noise
        row = train_epoch(
            ddp, optimizer, data, runtime, epoch, ctx, workers=0, acceptance=False
        )
        if epoch == 30:
            ema.load_state_dict(model.state_dict())
            state.update(ema_active=True, base_lr=1e-4)
        if any(not math.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise FloatingPointError(row)
        if row["optimizer_steps"] != steps or row["sampled_frames"] != size:
            raise ValueError("Unexpected exposure")
        state.update(
            epoch=epoch,
            optimizer_steps=epoch * steps,
            exposures=epoch * size,
            high_kl=state["high_kl"] + 1 if row["train_epoch_mean_kl"] > 500 else 0,
        )
        row.update(
            epoch=epoch,
            base_lr=lr,
            cond_scales_lr=cond_lr,
            noise_scale=noise,
            training_kl_weight=1e-6 * noise,
            cond_scales=scales.detach().tolist(),
        )
        state["history"].append(row)
        if epoch % 10 == 0 and state["high_kl"] < 3:
            folder = root / "evaluations" / f"epoch_{epoch:05d}"
            obs = {"epoch": epoch}
            for kind, net in (("raw", model), ("ema", ema)):
                if kind == "ema" and epoch < 40:
                    continue
                metrics = evaluate(
                    net,
                    data,
                    ids["validation"],
                    ctx,
                    folder / kind,
                    temporal_diagnostics=True,
                )["metrics"]
                metrics["cond_scales"] = net.node_decoder.cond_scales.detach().tolist()
                obs[kind] = metrics
                loss = metrics["uvp_total_loss"]
                if not math.isfinite(loss):
                    raise ValueError("Nonfinite Validation loss")
                print(
                    timestamp(),
                    epoch,
                    kind,
                    loss,
                    metrics["area_uv_relative_rmse"],
                    flush=True,
                )
                if epoch >= 30 and loss < state["best"].get(kind, {}).get(
                    "best_total_loss", math.inf
                ):
                    filename = f"{kind}_{epoch:05d}.pt"
                    best = dict(
                        best_checkpoint=filename,
                        best_epoch=epoch,
                        kind=kind,
                        best_total_loss=loss,
                        best_evaluation=str((folder / kind).relative_to(root)),
                    )
                    ctx.primary_call(
                        lambda: atomic_checkpoint(
                            root / filename,
                            dict(
                                format=CHECKPOINT_FORMAT,
                                metadata=meta,
                                model=net.state_dict(),
                                state=dict(epoch=epoch, kind=kind, selection=best),
                            ),
                        )
                    )
                    state["best"][kind] = best

            def decide():
                if epoch >= 40:
                    schedule(state, epoch, obs["ema"]["uvp_total_loss"])
                if epoch == 2000 and not state["stopped"]:
                    state.update(stopped=True, stop_reason="max_epochs")
                return {
                    k: state[k]
                    for k in ("base_lr", "plateau", "stopped", "stop_reason")
                }

            state.update(ctx.primary_call(decide))
            if epoch % 50 == 0 or state["stopped"]:
                obs["train24"] = evaluate(
                    model,
                    data,
                    ids["train"],
                    ctx,
                    folder / "train24",
                    temporal_diagnostics=True,
                )["metrics"]
                if not math.isfinite(obs["train24"]["uvp_total_loss"]):
                    raise FloatingPointError("Nonfinite Train24 loss")
            state["evaluations"].append(obs)
            if state["best"]:
                state["selection"] = min(
                    state["best"].values(), key=lambda x: x["best_total_loss"]
                )
        row["wall_seconds"] = time.monotonic() - start
        if ctx.primary:
            print(timestamp(), epoch, row, flush=True)
        state["updated"] = timestamp()
        save_state(root, model, optimizer, dict(state, ema=ema.state_dict()), meta, ctx)

        def commit_progress():
            for kind, best in state["best"].items():
                current = root / best["best_checkpoint"]
                link(current, root / f"best_{kind}.pt")
                for old in root.glob(f"{kind}_[0-9][0-9][0-9][0-9][0-9].pt"):
                    if old != current:
                        old.unlink()
            write_json(root / "progress.json", state)

        ctx.primary_call(commit_progress)
        if state["high_kl"] >= 3:
            raise RuntimeError("Three consecutive epoch mean KL values above 500")
    ctx.primary_call(lambda: publish(root, model, data, meta, state, ctx.device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "resume", "export"])
    for key in ("data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    context = Context()
    try:
        run(parser.parse_args(), context)
    finally:
        context.close()
