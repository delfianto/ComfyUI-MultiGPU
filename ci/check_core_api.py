"""Import the fork against a real stable ComfyUI checkout and validate patched APIs."""

import argparse
import asyncio
import inspect
import sys
import tempfile
import weakref
from pathlib import Path


def check_transfers(cards: int):
    """Check exact copies independently of ComfyUI and the fork."""
    import torch

    if torch.cuda.device_count() < cards:
        raise RuntimeError(f"Audit requires {cards} visible CUDA device(s)")
    count = 1024 * 1024
    for index in range(cards):
        device = torch.device("cuda", index)
        with torch.cuda.device(device):
            reference = torch.arange(count, dtype=torch.int32, device=device)
            for pinned in (False, True):
                source = torch.arange(count, dtype=torch.int32, pin_memory=pinned)
                for _ in range(3):
                    copied = source.to(device, non_blocking=pinned)
                    mismatch = (reference != copied).sum().item()
                    if mismatch or not torch.equal(copied.cpu(), source):
                        raise RuntimeError(
                            f"{device} transfer check failed before core import "
                            f"(pinned={pinned}, GPU mismatches={mismatch}/{count})"
                        )
        print(f"{device} passed CPU transfer checks", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("comfyui", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-donor", action="store_true", help="Test CUDA 0 with CPU donor storage")
    mode.add_argument(
        "--dual-gpu", action="store_true", help="Test donor placement on CUDA 0 and 1"
    )
    parser.add_argument("--aimdo", action="store_true", help="Exercise DynamicVRAM on CUDA 0")
    parser.add_argument(
        "--h3-audio", type=Path, help="MiniMax H3 audio VAE for a silent round trip"
    )
    parser.add_argument(
        "--h3-unet", type=Path, help="MiniMax H3 packed diffusion model for a layer check"
    )
    parser.add_argument(
        "--h3-loras",
        type=Path,
        nargs=2,
        help="Two overlapping H3 LoRAs for automatic CPU offload and restoration",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Complete SD 1.x or SDXL checkpoint for component parity"
    )
    parser.add_argument("--vision", type=Path, help="CLIP Vision H weights for embedding parity")
    parser.add_argument(
        "--upscale-model",
        type=Path,
        help="Spandrel upscale model for UpscaleModelLoaderMultiGPU GPU/CPU parity",
    )
    parser.add_argument(
        "--model-patch",
        type=Path,
        help="Model patch weights (e.g. SUPIR) for ModelPatchLoader dynamic and CPU donor splits",
    )
    parser.add_argument(
        "--clip-probe",
        action="append",
        default=[],
        metavar="TYPE:PATH",
        help="Modern CLIP family probe as TYPE:PATH (repeatable)",
    )
    parser.add_argument(
        "--unet-probe",
        type=Path,
        action="append",
        default=[],
        help="Modern quantized/safetensor diffusion model for dynamic and donor layer parity",
    )
    parser.add_argument(
        "--kandinsky-sr2",
        type=Path,
        help="Kandinsky-ImageSR-2.0 checkpoint for optional provider dynamic and CPU donor check",
    )
    parser.add_argument(
        "--kandinsky-vae",
        type=Path,
        help="FLUX.1 16-channel VAE (ae.safetensors) paired with --kandinsky-sr2",
    )
    parser.add_argument(
        "--stress-cycles",
        type=int,
        default=0,
        help="Repeat checkpoint and H3 LoRA load/unload checks",
    )
    parser.add_argument(
        "--switching-rounds",
        type=int,
        default=1,
        help="Repeat all supplied --aimdo model-family probes to verify zero VRAM growth",
    )
    args = parser.parse_args()
    if args.switching_rounds < 1:
        parser.error("--switching-rounds must be >= 1")
    if args.stress_cycles < 0 or (
        args.stress_cycles and not (args.aimdo and args.checkpoint and args.h3_loras)
    ):
        parser.error(
            "Stress cycles require --aimdo, --checkpoint and --h3-loras and a nonnegative count"
        )
    if args.h3_loras and not args.h3_unet:
        parser.error("--h3-loras requires --h3-unet")
    if bool(args.kandinsky_sr2) != bool(args.kandinsky_vae):
        parser.error("--kandinsky-sr2 and --kandinsky-vae must be provided together")
    if args.aimdo and not args.cpu_donor:
        parser.error("--aimdo requires --cpu-donor")
    has_model_checks = bool(
        args.h3_audio
        or args.h3_unet
        or args.checkpoint
        or args.vision
        or args.upscale_model
        or args.model_patch
        or args.clip_probe
        or args.unet_probe
        or args.kandinsky_sr2
    )
    if has_model_checks and not args.aimdo:
        parser.error("Model checks require --aimdo and --cpu-donor")
    donor = "cuda:1" if args.dual_gpu else "cpu" if args.cpu_donor else None
    if donor:
        check_transfers(2 if args.dual_gpu else 1)
    core = args.comfyui.resolve()
    sys.path.insert(0, str(core))
    # Keep CI CPU-only unless a donor check was requested.
    sys.argv = [str(core / "main.py")] + ([] if donor else ["--cpu"])
    import comfy.options

    comfy.options.enable_args_parsing()
    if args.aimdo:
        import comfy_aimdo.control as control

        control.init()
    import comfy.model_management as mm
    import comfy.model_patcher as mp

    if args.aimdo:
        import comfy.memory_management

        if not control.init_devices([(0, 0)]):
            raise RuntimeError("AIMDO could not initialize CUDA 0")
        mp.CoreModelPatcher = mp.ModelPatcherDynamic
        comfy.memory_management.aimdo_enabled = True
    import comfy.sample
    import comfy.sd
    import folder_paths
    import nodes
    import server
    import torch
    from app.assets.manager import NoAssets
    from comfy.cli_args import args as core_args
    from comfy.supported_models_base import BASE

    if not donor:
        assert mm.cpu_state == mm.CPUState.CPU, "Stable API audit must use CPU mode"
    required = {
        "UNETLoaderPipelineMultiGPU",
        "CheckpointLoaderAdvancedMultiGPU",
        "CheckpointLoaderAdvancedDisTorch2MultiGPU",
        "MultiGPUDevicePlan",
        "DistributeModelDisTorch2",
        "UNETLoaderMultiGPU",
        "VAELoaderMultiGPU",
        "CLIPLoaderMultiGPU",
        "DualCLIPLoaderMultiGPU",
        "TripleCLIPLoaderMultiGPU",
        "QuadrupleCLIPLoaderMultiGPU",
        "CLIPVisionLoaderMultiGPU",
        "VAELoaderDisTorch2MultiGPU",
        "UNETLoaderDisTorch2MultiGPU",
        "CLIPLoaderDisTorch2MultiGPU",
        "CheckpointLoaderSimpleDisTorch2MultiGPU",
    }
    # Check native signatures before loading the fork so a wrapper cannot mask drift.
    assert set(inspect.signature(mm.load_models_gpu).parameters) == {
        "models",
        "memory_required",
        "force_patch_weights",
        "minimum_memory_required",
        "force_full_load",
    }
    assert set(inspect.signature(mm.free_memory).parameters) == {
        "memory_required",
        "device",
        "keep_loaded",
        "for_dynamic",
        "pins_required",
        "ram_required",
    }
    assert set(inspect.signature(mp.ModelPatcher.partially_load).parameters) == {
        "self",
        "device_to",
        "extra_memory",
        "force_patch_weights",
    }
    assert "fast_disk" in inspect.signature(mp.ModelPatcher).parameters
    assert "device" in inspect.signature(BASE.set_inference_dtype).parameters
    assert hasattr(BASE, "quant_config")
    assert "device" in inspect.signature(comfy.sd.VAE).parameters
    assert "modules" in inspect.signature(mp.ModelPatcherDynamic._load_list).parameters
    assert "memory_to_free" in inspect.signature(mp.ModelPatcher.partially_unload).parameters
    assert "key" in inspect.signature(mp.ModelPatcher.pin_weight_to_device).parameters
    native = (mp.ModelPatcher.partially_load, mp.ModelPatcher.partially_unload, mm.soft_empty_cache)
    single = (mm.free_memory, mm.current_stream)
    selectors = (mm.get_torch_device, mm.text_encoder_device, mm.unet_offload_device)
    runtime = (
        comfy.sample.sample,
        comfy.sample.sample_custom,
        comfy.sd.VAE.decode,
        comfy.sd.CLIP.encode_from_tokens,
    )
    traversal = mp.ModelPatcherDynamic._load_list
    native_size = mp.ModelPatcher.model_size
    constructor = mp.ModelPatcherDynamic.__new__
    scheduler = mm.load_models_gpu
    with tempfile.TemporaryDirectory(prefix="mgpu-api-") as directory:
        Path(directory, "ComfyUI-MultiGPU").symlink_to(Path(__file__).resolve().parents[1])
        if args.kandinsky_sr2:
            ksr_pack = Path("/data/custom_nodes/ComfyUI-Kandinsky-ImageSR2")
            if ksr_pack.is_dir():
                Path(directory, "ComfyUI-Kandinsky-ImageSR2").symlink_to(ksr_pack)
        folder_paths.add_model_folder_path("custom_nodes", directory)

        async def initialize():
            server.PromptServer(asyncio.get_running_loop(), NoAssets(core_args))
            await nodes.init_extra_nodes(init_api_nodes=False)

        asyncio.run(initialize())
    missing = required - nodes.NODE_CLASS_MAPPINGS.keys()
    if missing:
        raise AssertionError(f"Missing MultiGPU loaders: {sorted(missing)}")
    for name in required:
        node = nodes.NODE_CLASS_MAPPINGS[name]
        schema = node.INPUT_TYPES()
        assert schema["required"], name
        assert callable(getattr(node, node.FUNCTION)), name
    # Compare live schemas instead of maintaining another family allow-list.
    from comfy_api.latest._io import _ComfyNodeInternal

    registry = nodes.NODE_CLASS_MAPPINGS
    paired_loaders = (
        "UNETLoader",
        "CLIPLoader",
        "DualCLIPLoader",
        "TripleCLIPLoader",
        "QuadrupleCLIPLoader",
        "CLIPVisionLoader",
        "VAELoader",
        "CheckpointLoaderSimple",
        "ImageOnlyCheckpointLoader",
        "unCLIPCheckpointLoader",
        "ControlNetLoader",
        "DiffusersLoader",
        "DiffControlNetLoader",
        "LTXAVTextEncoderLoader",
        "LTXVAudioVAELoader",
        "AudioEncoderLoader",
        "ModelPatchLoader",
        "LatentUpscaleModelLoader",
        "OpticalFlowLoader",
        "LoadDA3Model",
        "LoadMoGeModel",
        "LoadBackgroundRemovalModel",
        "SAM3DBody_Loader",
    )
    for name in paired_loaders:
        if name not in registry:
            continue
        source = registry[name]
        schema = source.INPUT_TYPES()["required"]
        for suffix in ("MultiGPU", "DisTorch2MultiGPU"):
            wrapper = registry[name + suffix]
            assert not issubclass(wrapper, _ComfyNodeInternal), name + suffix
            assert tuple(wrapper.RETURN_TYPES) == tuple(source.RETURN_TYPES), name
            wrapper_inputs = wrapper.INPUT_TYPES()
            inputs = wrapper_inputs["required"]
            assert inputs.keys() == schema.keys(), name
            assert not (inputs.keys() & wrapper_inputs.get("optional", {}).keys()), name + suffix
            for field in ("type", "weight_dtype"):
                if field in schema:
                    assert inputs[field][0] == schema[field][0], (name, field)
        print(f"Native schema matched both wrappers for {name}")
    for name in ("UpscaleModelLoader", "FrameInterpolationModelLoader"):
        if name not in registry:
            continue
        source = registry[name]
        schema = source.INPUT_TYPES()["required"]
        wrapper = registry[name + "MultiGPU"]
        assert not issubclass(wrapper, _ComfyNodeInternal), name + "MultiGPU"
        assert tuple(wrapper.RETURN_TYPES) == tuple(source.RETURN_TYPES), name
        wrapper_inputs = wrapper.INPUT_TYPES()
        assert wrapper_inputs["required"].keys() == schema.keys(), name
        assert "device" in wrapper_inputs.get("optional", {}), name
        print(f"Native schema matched standard wrapper for {name}")
    assert {
        "model_options",
        "te_model_options",
        "output_model",
        "output_clip",
        "output_vae",
        "disable_dynamic",
    } <= inspect.signature(comfy.sd.load_checkpoint_guess_config).parameters.keys()
    implementation = next(
        module
        for name, module in tuple(sys.modules.items())
        if name.endswith("ComfyUI-MultiGPU.src")
    )
    assert selectors == (mm.get_torch_device, mm.text_encoder_device, mm.unet_offload_device)
    if torch.cuda.device_count() < 2 and mm.text_encoder_device() == mm.get_torch_device():
        assert runtime == (
            comfy.sample.sample,
            comfy.sample.sample_custom,
            comfy.sd.VAE.decode,
            comfy.sd.CLIP.encode_from_tokens,
        )
    assert mm.load_models_gpu is scheduler
    register = implementation.register_patched_safetensor_modelpatcher
    # Execute the annotated branch with real core patchers and tiny CPU weights.
    # Signatures alone cannot detect calls made on the wrong wrapper object.
    model = torch.nn.Linear(2, 2)
    patcher = mp.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    ordinary = patcher.clone()
    setattr(patcher, "_distorch_v2_meta", {"full_allocation": "cpu,1#cpu", "eject_models": False})
    register(patcher)
    assert mp.ModelPatcherDynamic._load_list is traversal
    register(patcher)
    assert mm.load_models_gpu is scheduler
    mm.load_models_gpu([])
    temporary = patcher.clone()
    probe = weakref.ref(temporary)
    del temporary
    assert probe() is None, "DisTorch retained a clone through its own load handlers"
    assert not hasattr(ordinary, "_distorch_v2_meta")
    assert ordinary.partially_load.__func__ is native[0]
    assert ordinary.partially_unload.__func__ is native[1]
    assert not hasattr(model, "_distorch_v2_meta")
    assert native == (
        mp.ModelPatcher.partially_load,
        mp.ModelPatcher.partially_unload,
        mm.soft_empty_cache,
    )
    if torch.cuda.device_count() < 2:
        assert single == (mm.free_memory, mm.current_stream)
    mm.load_models_gpu([patcher], force_full_load=True)
    assert model.weight.device.type == "cpu"
    assert patcher.loaded_size() == sum(p.numel() * p.element_size() for p in model.parameters())
    assert patcher.partially_load(torch.device("cpu")) == 0
    mm.unload_all_models()
    mm.load_models_gpu([ordinary], force_full_load=True)
    assert not hasattr(ordinary, "_distorch_cached_assignments")
    mm.unload_all_models()
    for mode in ("merged", "runtime", "auto", "native"):
        check_lora_switches(mp, mm, register, mode)
    check_synthetic_specialty(nodes, folder_paths, mm, donor=bool(donor))
    check_embedded_vision_checkpoints(nodes, folder_paths, mm, donor=bool(donor))
    if donor:
        import comfy.ops

        with torch.inference_mode():
            torch.manual_seed(123)
            layers = [comfy.ops.manual_cast.Linear(1024, 1024) for _ in range(4)]
            for layer in layers:
                # AIMDO leaves both parameters lazy until checkpoint assignment.
                layer.weight = torch.nn.Parameter(torch.eye(1024))
                layer.bias = torch.nn.Parameter(torch.full((1024,), 0.25))
            network = torch.nn.Sequential(*layers)
            inputs = torch.randn(2, 1024)
            expected = network(inputs)
            compute = torch.device("cuda:0")
            distributed = mp.ModelPatcher(network, compute, torch.device("cpu"))
            setattr(
                distributed,
                "_distorch_v2_meta",
                {"full_allocation": f"cuda:0,9mb;{donor},*#cuda:0", "eject_models": False},
            )
            register(distributed)
            setattr(distributed, "is_clip", True)
            mm.load_models_gpu([distributed])
            devices = [str(layer.weight.device) for layer in layers]
            assert set(devices) == {"cuda:0", donor}, devices
            compute_bytes = sum(
                p.numel() * p.element_size() for p in network.parameters() if p.device == compute
            )
            assert distributed.loaded_size() == compute_bytes
            assert distributed.model_size() == compute_bytes
            assert mm.LoadedModel(distributed).model_memory_required(compute) == 0
            assert distributed.partially_load(compute) == 0
            freed = distributed.partially_unload(torch.device("cpu"), 1)
            if donor == "cpu":
                assert 0 < freed < compute_bytes
                assert distributed.loaded_size() == compute_bytes - freed
                torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
                assert distributed.partially_load(compute) == freed
            else:
                assert freed == 0
            assert distributed.loaded_size() == compute_bytes
            torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
            mm.unload_all_models()
            assert distributed.loaded_size() == 0
            assert all(p.device.type == "cpu" for p in network.parameters())
            mm.load_models_gpu([distributed])
            assert distributed.loaded_size() == compute_bytes
            torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
            mm.unload_all_models()
            patched = distributed.clone()
            patched._distorch_v2_meta["lora_mode"] = "native"
            assert patched.add_patches(
                {f"{i}.bias": (torch.full((1024,), 0.5),) for i in range(len(layers))}
            )
            mm.load_models_gpu([patched])
            for budget in (9, 5, 9):
                patched._distorch_v2_meta["full_allocation"] = f"cuda:0,{budget}mb;{donor},*#cuda:0"
                patched.partially_load(compute)
                patched.partially_load(compute)
                assert {str(layer.weight.device) for layer in layers} == {"cuda:0", donor}
                for layer in layers:
                    assert len(layer.bias_function) == int(layer.weight.device != compute)
                torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected + 2)
            mm.load_models_gpu([distributed])
            assert all(not layer.bias_function for layer in layers)
            torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
            mm.unload_all_models()
            print(f"Distributed forward pass matched CPU reference: {devices}")
    if args.aimdo:
        import gc

        assert implementation._aimdo_device_ready(torch.device("cuda:0")) is True
        baseline_loaded = {id(m) for m in mm.loaded_models()}
        round1_allocated: int | None = None
        for sw_round in range(args.switching_rounds):
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                if args.checkpoint and not args.stress_cycles:
                    check_checkpoint(args.checkpoint, nodes, folder_paths, mm)
                if args.vision:
                    check_vision(args.vision, nodes, folder_paths, mm)
                if args.upscale_model:
                    check_upscale_model(args.upscale_model, nodes, folder_paths, mm)
                if args.model_patch:
                    check_model_patch(args.model_patch, nodes, folder_paths, mm)
                for clip_spec in args.clip_probe:
                    check_clip_family(clip_spec, nodes, folder_paths, mm)
                for unet_path in args.unet_probe:
                    check_modern_unet(unet_path, nodes, folder_paths, mm)
                if args.kandinsky_sr2:
                    check_kandinsky_sr2(
                        args.kandinsky_sr2, args.kandinsky_vae, nodes, folder_paths, mm
                    )
                if args.h3_audio:
                    check_audio(args.h3_audio, nodes, folder_paths, mm, mp)
                if args.h3_unet:
                    check_quantized(args.h3_unet, nodes, folder_paths, mm)
                    if args.stress_cycles:
                        stress_lifecycle(args, nodes, folder_paths, mm)
                    elif args.h3_loras:
                        check_lora_stack(args.h3_unet, args.h3_loras, nodes, folder_paths, mm)
            mm.unload_all_models()
            mm.reset_cast_buffers()
            gc.collect()
            mm.soft_empty_cache()
            torch.cuda.synchronize()
            survivors = [m for m in mm.loaded_models() if id(m) not in baseline_loaded]
            assert not survivors, f"Models survived multi-family cleanup: {survivors}"
            allocated_bytes = torch.cuda.memory_allocated()
            reserved_bytes = torch.cuda.memory_reserved()
            peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
            free_b, total_b = torch.cuda.mem_get_info()
            used_mib = (total_b - free_b) / (1024**2)
            # One-time cuBLAS / RoPE / modulation buffers (< 4 MiB) may remain cached
            # after round 1, but subsequent rounds must exhibit zero memory growth.
            assert allocated_bytes < 4 * 1024**2, (
                f"Unexpected residual PyTorch CUDA allocation: {allocated_bytes} bytes"
            )
            if round1_allocated is None:
                round1_allocated = allocated_bytes
            else:
                assert allocated_bytes <= round1_allocated, (
                    f"PyTorch CUDA allocation grew across rounds: "
                    f"{round1_allocated} -> {allocated_bytes} bytes"
                )
            print(
                f"Multi-family switching round {sw_round + 1}/{args.switching_rounds}: "
                f"allocated={allocated_bytes / (1024**2):.2f} MiB "
                f"reserved={reserved_bytes / (1024**2):.1f} MiB "
                f"peak={peak_mib:.1f} MiB device_used={used_mib:.1f} MiB"
            )
        assert mp.CoreModelPatcher is mp.ModelPatcherDynamic
    assert selectors == (mm.get_torch_device, mm.text_encoder_device, mm.unet_offload_device)
    if donor:
        with implementation.multigpu_runtime_device_guard("cpu"):
            assert selectors == (
                mm.get_torch_device,
                mm.text_encoder_device,
                mm.unet_offload_device,
            )
            assert implementation.get_current_device() == torch.device("cpu")
            with implementation.multigpu_runtime_device_guard("cuda:0"):
                assert mm.get_torch_device() == torch.device("cuda:0")
            assert implementation.get_current_device() == torch.device("cpu")
        assert mm.get_torch_device is selectors[0]
    assert constructor is mp.ModelPatcherDynamic.__new__
    assert mp.ModelPatcher.model_size is native_size
    assert scheduler is mm.load_models_gpu
    assert single == (mm.free_memory, mm.current_stream)
    assert traversal is mp.ModelPatcherDynamic._load_list
    assert runtime == (
        comfy.sample.sample,
        comfy.sample.sample_custom,
        comfy.sd.VAE.decode,
        comfy.sd.CLIP.encode_from_tokens,
    )
    print(f"Stable API import passed: {len(required)} loader schemas and unchanged core functions")


def check_lora_switches(mp, mm, register, mode):
    """Exercise core clone, adapter application and restoration on CPU in CI."""
    import comfy.ops
    import torch
    from comfy.weight_adapter.lora import LoRAAdapter

    cpu = torch.device("cpu")
    with torch.inference_mode():
        layer = comfy.ops.manual_cast.Linear(2, 2, bias=False)
        net = torch.nn.Sequential(layer)
        layer.weight = torch.nn.Parameter(torch.eye(2))
        base = mp.ModelPatcher(net, cpu, cpu)
        setattr(
            base,
            "_distorch_v2_meta",
            {"full_allocation": "cpu,1#cpu", "eject_models": False, "lora_mode": mode},
        )
        register(base)
        a = base.clone()
        up = torch.tensor([[1.0], [0.0]])
        down = torch.tensor([[0.0, 1.0]])
        patch = LoRAAdapter(set(), (up, down, 1.0, None, None, None))
        assert a.add_patches({"0.weight": patch})
        both = a.clone()
        assert both._distorch_v2_meta == base._distorch_v2_meta
        assert both._distorch_v2_meta is not base._distorch_v2_meta
        assert both.partially_load is not a.partially_load
        other = LoRAAdapter(set(), (down.T, up.T, 1.0, None, None, None))
        assert both.add_patches({"0.weight": other})
        try:
            for model, expected in (
                (base, [1.0, 2.0]),
                (a, [3.0, 2.0]),
                (both, [3.0, 3.0]),
                (base, [1.0, 2.0]),
            ):
                mm.load_models_gpu([model], force_full_load=True)
                model.partially_load(cpu)
                assert len(layer.weight_function) == int(mode == "runtime" and model is not base)
                torch.testing.assert_close(net(torch.tensor([1.0, 2.0])), torch.tensor(expected))
                if model is both:
                    for choice in ("runtime", "merged", "native", "auto", mode):
                        model._distorch_v2_meta["lora_mode"] = choice
                        model.partially_load(cpu)
                        assert len(layer.weight_function) == int(choice == "runtime")
                        torch.testing.assert_close(
                            net(torch.tensor([1.0, 2.0])), torch.tensor(expected)
                        )
                    model.partially_load(cpu, force_patch_weights=True)
                    assert not layer.weight_function
                    torch.testing.assert_close(
                        net(torch.tensor([1.0, 2.0])), torch.tensor(expected)
                    )
                    model.partially_load(cpu)
                    assert len(layer.weight_function) == int(mode == "runtime")
        finally:
            mm.unload_all_models()
        assert not layer.weight_function
        print(f"DisTorch {mode} stacked LoRA and base restoration passed")


def register_weight(path, category, folder_paths):
    path = path.resolve(strict=True)
    folder_paths.add_model_folder_path(category, str(path.parent), is_default=True)
    assert Path(folder_paths.get_full_path_or_raise(category, path.name)).resolve() == path
    return path.name


def check_checkpoint(path, nodes, folder_paths, mm):
    """Compare a complete SD 1.x or SDXL checkpoint with the native loader."""
    import gc

    import torch

    name = register_weight(path, "checkpoints", folder_paths)
    registry = nodes.NODE_CLASS_MAPPINGS
    gpu = "cuda:0"

    def probe(values):
        model, clip, vae = values
        assert all(p.cached_patcher_init for p in (model, clip.patcher, vae.patcher))
        tokens = clip.encode_from_tokens(clip.tokenize("blue vase"), return_pooled=False).cpu()
        pixels = vae.decode(torch.zeros(1, 4, 8, 8)).cpu()
        assert torch.isfinite(tokens).all() and torch.isfinite(pixels).all()
        mm.load_models_gpu([model])
        return tokens, pixels

    try:
        reference = probe(registry["CheckpointLoaderSimple"]().load_checkpoint(name))
        mm.unload_all_models()
        standard = registry["CheckpointLoaderAdvancedMultiGPU"]()
        torch.testing.assert_close(probe(standard.load_checkpoint(name, gpu, gpu, gpu)), reference)
        mm.unload_all_models()
        fixed = registry["CheckpointLoaderAdvancedDisTorch2MultiGPU"]()
        values = fixed.load_checkpoint(
            name,
            gpu,
            0.5,
            "cpu",
            gpu,
            0.1,
            "cpu",
            "cpu",
            clip_expert_mode_allocations="auto",
            eject_models=False,
        )
        probe(values)
        model, clip, vae = values
        assert not model.is_dynamic() and clip.patcher.is_dynamic()
        assert vae.device.type == "cpu"
        assert {p.device.type for p in model.model.parameters()} == {"cuda", "cpu"}
        print("Native checkpoint parity and independent placement passed")
    finally:
        mm.unload_all_models()
        gc.collect()


def check_vision(path, nodes, folder_paths, mm):
    """Test standalone and embedded-checkpoint vision encoders across GPU, donor split and CPU."""
    import torch

    name = register_weight(path, "clip_vision", folder_paths)
    standalone_ref = (
        nodes.NODE_CLASS_MAPPINGS["CLIPVisionLoader"]()
        .load_clip(name)[0]
        .encode_image(torch.zeros(1, 224, 224, 3))
        .image_embeds.cpu()
        .float()
    )
    mm.unload_all_models()

    loader = nodes.NODE_CLASS_MAPPINGS["CLIPVisionLoaderDisTorch2MultiGPU"]()
    for device, budget in (("cuda:0", 0.0), ("cuda:0", 0.5), ("cpu", 0.0)):
        try:
            (vision,) = loader.override(
                clip_name=name,
                device=device,
                virtual_vram_gb=budget,
                donor_device="cpu",
                eject_models=False,
            )
            assert vision.load_device == vision.patcher.load_device == torch.device(device)
            embedding = vision.encode_image(torch.zeros(1, 224, 224, 3)).image_embeds.cpu().float()
            assert torch.isfinite(embedding).all()
            assert torch.nn.functional.cosine_similarity(standalone_ref, embedding).item() > 0.9999
        finally:
            mm.unload_all_models()
    print("CLIP Vision dynamic, fixed and CPU embeddings passed")
    check_embedded_vision_checkpoints(
        nodes,
        folder_paths,
        mm,
        donor=True,
        vision_path=path,
        reference_embedding=standalone_ref,
    )


def check_audio(path, nodes, folder_paths, mm, mp):
    import torch

    name = register_weight(path, "vae", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["VAELoaderDisTorch2MultiGPU"]()
    for budget in (0.0, 0.25):
        (vae,) = loader.override(
            vae_name=name,
            compute_device="cuda:0",
            donor_device="cpu",
            virtual_vram_gb=budget,
            eject_models=False,
        )
        try:
            assert vae.patcher.is_dynamic() == (budget == 0)
            assert mp.CoreModelPatcher is mp.ModelPatcherDynamic
            signal = torch.zeros(1, 48000, 2)
            latent = vae.encode(signal)
            result = vae.decode(latent)
            assert torch.isfinite(latent).all() and torch.isfinite(result).all()
            assert result.shape == signal.shape
            if budget:
                assert {p.device.type for p in vae.first_stage_model.parameters()} == {
                    "cuda",
                    "cpu",
                }
            print(f"H3 audio round trip passed with {budget} GiB donor")
        finally:
            mm.unload_all_models()


def check_quantized(path, nodes, folder_paths, mm):
    import torch
    from comfy_kitchen.tensor import QuantizedTensor

    name = register_weight(path, "diffusion_models", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["UNETLoaderDisTorch2MultiGPU"]()
    (model,) = loader.override(
        unet_name=name,
        weight_dtype="default",
        compute_device="cuda:0",
        donor_device="cpu",
        virtual_vram_gb=12,
        eject_models=False,
    )
    try:
        device = torch.device("cuda:0")
        reference = {}
        for _ in range(2):
            mm.load_models_gpu([model])
            for source in ("cpu", "cuda:0"):
                layer = next(
                    m
                    for m in model.model.modules()
                    if isinstance(getattr(m, "weight", None), QuantizedTensor)
                    and m.weight.ndim == 2
                    and str(m.weight.device) == source
                )
                result = layer(
                    torch.ones(1, layer.weight.shape[1], device=device, dtype=torch.bfloat16)
                )
                assert torch.isfinite(result).all()
                if source in reference:
                    torch.testing.assert_close(result.cpu(), reference[source])
                else:
                    reference[source] = result.cpu()
            assert model.loaded_size() > 0
            print(f"H3 quantized layers passed, compute bytes {model.loaded_size()}")
            before = model.loaded_size()
            mm.free_memory(mm.get_free_memory(device) + 64 * 1024**2, device)
            assert 0 < model.loaded_size() < before
            print(f"Partial eviction released {before - model.loaded_size()} compute bytes")
            mm.free_memory(mm.get_free_memory(device) + before, device)
            assert model.loaded_size() == 0
    finally:
        mm.unload_all_models()


def stress_lifecycle(args, nodes, folder_paths, mm):
    """Alternate complete checkpoints with dynamic and fixed packed model loads."""
    import gc

    import torch

    baseline = {id(model) for model in mm.loaded_models()}
    for cycle in range(args.stress_cycles):
        torch.cuda.reset_peak_memory_stats()
        check_checkpoint(args.checkpoint, nodes, folder_paths, mm)
        refs = []
        for mode in (None, "native"):
            refs.extend(
                check_lora_stack(args.h3_unet, args.h3_loras, nodes, folder_paths, mm, mode)
            )
            mm.reset_cast_buffers()
            gc.collect()
            mm.soft_empty_cache()
            torch.cuda.synchronize()
            assert {id(model) for model in mm.loaded_models()} <= baseline, [
                (type(m).__name__, getattr(m, "load_device", None))
                for m in mm.loaded_models()
                if id(m) not in baseline
            ]
            assert all(ref() is None for ref in refs), "H3 patcher or model survived unload"
        mib = 1024**2
        free, total = torch.cuda.mem_get_info()
        print(
            f"Cycle {cycle + 1}: allocated={torch.cuda.memory_allocated() / mib:.1f} MiB "
            f"reserved={torch.cuda.memory_reserved() / mib:.1f} MiB "
            f"peak={torch.cuda.max_memory_allocated() / mib:.1f} MiB "
            f"device_used={(total - free) / mib:.1f} MiB"
        )


def check_lora_stack(path, adapters, nodes, folder_paths, mm, mode=None):
    """Compare the same packed layers across clone switches with a 4 GiB request."""
    import comfy.sd
    import comfy.utils
    import torch
    from comfy_kitchen.tensor import QuantizedTensor

    name = register_weight(path, "diffusion_models", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["UNETLoaderDisTorch2MultiGPU"]()
    (base,) = loader.override(
        unet_name=name,
        weight_dtype="default",
        compute_device="cuda:0",
        donor_device="cpu",
        virtual_vram_gb=12,
        eject_models=False,
        lora_mode=mode or "merged",
        expert_mode_allocations="" if mode else "auto",
    )
    assert bool(getattr(base, "_distorch_v2_meta", None)) == bool(mode)
    assert base.is_dynamic() == (mode is None)

    def add(model, adapter):
        data = comfy.utils.load_torch_file(str(adapter.resolve(strict=True)), safe_load=True)
        return comfy.sd.load_lora_for_models(model, None, data, 0.65, 0)[0]

    first = add(base, adapters[0])
    stacked = add(first, adapters[1])
    common = [
        n
        for n, m in base.model.named_modules()
        if isinstance(getattr(m, "weight", None), QuantizedTensor)
        and m.weight.ndim == 2
        and n + ".weight" in first.patches
        and len(stacked.patches.get(n + ".weight", ())) > len(first.patches[n + ".weight"])
    ]
    if not common:
        raise AssertionError("LoRAs must share a packed linear layer")

    def run(model):
        mm.load_models_gpu([model], memory_required=4 * 1024**3)
        values = []
        for key in (common[0], common[-1]):
            layer = model.model.get_submodule(key)
            data = torch.ones(1, layer.weight.shape[1], device="cuda:0", dtype=torch.bfloat16)
            values.append(layer(data).flatten().cpu())
        output = torch.cat(values)
        assert torch.isfinite(output).all()
        return output

    try:
        original = run(base)
        single = run(first)
        double = run(stacked)
        assert not torch.equal(original, single)
        assert not torch.equal(single, double)
        torch.testing.assert_close(run(base), original)
        print(f"H3 {mode or 'dynamic'} offload, LoRA stack and base restoration passed")
        return [weakref.ref(obj) for obj in (base, first, stacked, base.model)]
    finally:
        mm.unload_all_models()


def check_synthetic_specialty(nodes, folder_paths, mm, *, donor: bool):
    """Exercise V3 specialty wrappers (OpticalFlow RAFT + FrameInterpolation IFNet) end-to-end."""
    import comfy.ops
    import safetensors.torch
    import torch
    from comfy.ldm.raft.model import RAFT
    from comfy_extras.nodes_frame_interpolation import IFNet
    from comfy_extras.nodes_void import RaftOpticalFlow

    registry = nodes.NODE_CLASS_MAPPINGS
    if "OpticalFlowLoaderMultiGPU" not in registry:
        return

    with tempfile.TemporaryDirectory(prefix="mgpu-specialty-") as tmp:
        tmp_dir = Path(tmp)
        raft_path = tmp_dir / "synthetic_raft.safetensors"
        rife_path = tmp_dir / "synthetic_rife.safetensors"
        with torch.inference_mode():
            torch.manual_seed(7)
            raft_sd = {
                k: v.half().contiguous()
                for k, v in RAFT(
                    device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init
                )
                .to(torch.float32)
                .state_dict()
                .items()
            }
            # Initialize weights deterministically instead of uninitialized memory.
            for tensor in raft_sd.values():
                tensor.zero_()
            safetensors.torch.save_file(raft_sd, str(raft_path))

            ifnet = IFNet()
            rife_sd = {k: v.half().contiguous() for k, v in ifnet.state_dict().items()}
            for tensor in rife_sd.values():
                tensor.zero_()
            safetensors.torch.save_file(rife_sd, str(rife_path))

            raft_name = register_weight(raft_path, "optical_flow", folder_paths)
            rife_name = register_weight(rife_path, "frame_interpolation", folder_paths)

            caller_device = mm.get_torch_device()
            frames = torch.zeros(3, 128, 128, dtype=torch.uint8, device=caller_device)
            targets = [("cuda:0", 0.0), ("cuda:0", 0.01), ("cpu", 0.0)] if donor else [("cpu", 0.0)]
            opt_dt2 = registry["OpticalFlowLoaderDisTorch2MultiGPU"]()
            for target_dev, budget in targets:
                try:
                    (opt_patcher,) = opt_dt2.override(
                        model_name=raft_name,
                        compute_device=target_dev,
                        virtual_vram_gb=budget,
                        donor_device="cpu",
                        eject_models=False,
                    )
                    assert opt_patcher.load_device == torch.device(target_dev)
                    mm.load_models_gpu([opt_patcher])
                    flow_runner = RaftOpticalFlow(opt_patcher.model)
                    flow_a = flow_runner(frames, frames)
                    flow_b = flow_runner(frames, frames)
                    assert flow_a.device == caller_device and flow_b.device == caller_device
                    assert torch.isfinite(flow_a).all() and torch.isfinite(flow_b).all()
                    assert flow_runner.state, "RAFT warm-start state must persist in-place"
                finally:
                    mm.unload_all_models()

            interp_loader = registry["FrameInterpolationModelLoaderMultiGPU"]()
            interp_run = registry["FrameInterpolate"]
            clip_frames = torch.zeros(2, 64, 64, 3, dtype=torch.float32)
            for target_dev in ("cuda:0", "cpu") if donor else ("cpu",):
                try:
                    (interp_patcher,) = interp_loader.override(
                        model_name=rife_name, device=target_dev
                    )
                    assert interp_patcher.load_device == torch.device(target_dev)
                    (interpolated,) = interp_run.EXECUTE_NORMALIZED(
                        interp_patcher, clip_frames, 2
                    ).args
                    assert interpolated.shape == (3, 64, 64, 3)
                    assert torch.isfinite(interpolated).all()
                finally:
                    mm.unload_all_models()
    print("Synthetic RAFT optical flow and RIFE frame interpolation wrappers passed")


def check_embedded_vision_checkpoints(
    nodes,
    folder_paths,
    mm,
    *,
    donor: bool,
    vision_path: Path | None = None,
    reference_embedding=None,
):
    """Verify ImageOnlyCheckpointLoader* and unCLIPCheckpointLoader* with embedded CLIP_VISION."""
    import os

    import comfy.clip_vision
    import comfy.memory_management
    import comfy.ops
    import comfy.utils
    import safetensors.torch
    import torch
    from comfy.ldm.models.autoencoder import AutoencoderKL
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

    registry = nodes.NODE_CLASS_MAPPINGS
    required_wrappers = (
        "ImageOnlyCheckpointLoaderMultiGPU",
        "ImageOnlyCheckpointLoaderDisTorch2MultiGPU",
        "unCLIPCheckpointLoaderMultiGPU",
        "unCLIPCheckpointLoaderDisTorch2MultiGPU",
    )
    if any(name not in registry for name in required_wrappers):
        return

    with tempfile.TemporaryDirectory(prefix="mgpu-unclip-") as tmp:
        tmp_dir = Path(tmp)
        prev_aimdo = comfy.memory_management.aimdo_enabled
        comfy.memory_management.aimdo_enabled = False
        try:
            if vision_path is not None:
                adm_in_channels = 2048
                cv_raw = comfy.utils.load_torch_file(str(vision_path.resolve(strict=True)))
                ckpt_path = tmp_dir / "embedded_unclip_h.safetensors"
                label = f"real ViT-H ({vision_path.name})"
            else:
                adm_in_channels = 1536
                vitl_cfg = os.path.join(
                    os.path.dirname(comfy.clip_vision.__file__), "clip_vision_config_vitl.json"
                )
                vitl = comfy.clip_vision.ClipVisionModel(vitl_cfg)
                cv_raw = {
                    k: (
                        torch.arange(v.numel(), dtype=v.dtype, device="cpu").reshape(v.shape)
                        if not v.is_floating_point()
                        else torch.ones(v.shape, dtype=torch.float16, device="cpu")
                        if "norm" in k and k.endswith(".weight")
                        else torch.zeros(v.shape, dtype=torch.float16, device="cpu")
                    )
                    for k, v in vitl.model.state_dict().items()
                }
                ckpt_path = tmp_dir / "embedded_unclip_l.safetensors"
                label = "synthetic ViT-L"

            with torch.inference_mode():
                unet = UNetModel(
                    image_size=32,
                    in_channels=4,
                    out_channels=4,
                    model_channels=320,
                    num_res_blocks=[1],
                    channel_mult=[1],
                    transformer_depth=[1],
                    transformer_depth_output=[1, 1],
                    transformer_depth_middle=1,
                    use_spatial_transformer=True,
                    context_dim=1024,
                    num_classes="sequential",
                    adm_in_channels=adm_in_channels,
                    use_linear_in_transformer=True,
                    num_head_channels=64,
                    device="cpu",
                    dtype=torch.float16,
                    operations=comfy.ops.disable_weight_init,
                )
                sd = {
                    f"model.diffusion_model.{k}": torch.zeros(
                        v.shape, dtype=torch.float16, device="cpu"
                    )
                    for k, v in unet.state_dict().items()
                }
                ae = AutoencoderKL(
                    ddconfig={
                        "double_z": True,
                        "z_channels": 4,
                        "resolution": 256,
                        "in_channels": 3,
                        "out_ch": 3,
                        "ch": 128,
                        "ch_mult": [1, 2, 4, 4],
                        "num_res_blocks": 2,
                        "attn_resolutions": [],
                        "dropout": 0.0,
                    },
                    embed_dim=4,
                )
                for k, v in ae.state_dict().items():
                    sd[f"first_stage_model.{k}"] = torch.zeros(
                        v.shape, dtype=torch.float16, device="cpu"
                    )
                for k, v in cv_raw.items():
                    sd[f"embedder.model.visual.{k}"] = (
                        v.half().contiguous() if v.is_floating_point() else v.contiguous()
                    )
                safetensors.torch.save_file(sd, str(ckpt_path))
        finally:
            comfy.memory_management.aimdo_enabled = prev_aimdo

        with torch.inference_mode():
            ckpt_name = register_weight(ckpt_path, "checkpoints", folder_paths)
            sample_img = torch.zeros(1, 224, 224, 3)
            sample_latent = torch.zeros(1, 4, 8, 8)
            std_devices = ("cuda:0", "cpu") if donor else ("cpu",)
            dt2_targets = (
                (("cuda:0", 0.0), ("cuda:0", 0.005), ("cpu", 0.0)) if donor else (("cpu", 0.0),)
            )

            def verify_outputs(model, vae, clip_vision, target_dev: str, split: bool):
                expected = torch.device(target_dev)
                assert clip_vision is not None, "Embedded CLIP_VISION failed to load"
                assert model.load_device == expected, (model.load_device, expected)
                assert clip_vision.load_device == clip_vision.patcher.load_device == expected, (
                    clip_vision.load_device,
                    clip_vision.patcher.load_device,
                    expected,
                )
                assert vae.device == vae.patcher.load_device == expected, (
                    vae.device,
                    vae.patcher.load_device,
                    expected,
                )
                if target_dev == "cpu":
                    assert clip_vision.dtype == torch.float32
                if split:
                    mm.load_models_gpu([model])
                    param_devs = {p.device.type for p in model.model.parameters()}
                    assert param_devs == {"cuda", "cpu"}, param_devs
                emb = clip_vision.encode_image(sample_img).image_embeds.detach().cpu().float()
                assert torch.isfinite(emb).all()
                if reference_embedding is not None:
                    sim = torch.nn.functional.cosine_similarity(reference_embedding, emb).item()
                    assert sim > 0.9999, f"Embedded CLIP_VISION cosine similarity too low: {sim}"
                decoded = vae.decode(sample_latent).detach().cpu().float()
                assert decoded.shape == (1, 64, 64, 3) and torch.isfinite(decoded).all()

            img_std = registry["ImageOnlyCheckpointLoaderMultiGPU"]()
            unclip_std = registry["unCLIPCheckpointLoaderMultiGPU"]()
            for target_dev in std_devices:
                try:
                    model, clip_vision, vae = img_std.override(
                        ckpt_name=ckpt_name, device=target_dev
                    )
                    verify_outputs(model, vae, clip_vision, target_dev, split=False)
                finally:
                    mm.unload_all_models()
                try:
                    model, _clip, vae, clip_vision = unclip_std.override(
                        ckpt_name=ckpt_name, device=target_dev
                    )
                    verify_outputs(model, vae, clip_vision, target_dev, split=False)
                finally:
                    mm.unload_all_models()

            img_dt2 = registry["ImageOnlyCheckpointLoaderDisTorch2MultiGPU"]()
            unclip_dt2 = registry["unCLIPCheckpointLoaderDisTorch2MultiGPU"]()
            for target_dev, budget in dt2_targets:
                split = budget > 0.0 and target_dev != "cpu"
                try:
                    model, clip_vision, vae = img_dt2.override(
                        ckpt_name=ckpt_name,
                        compute_device=target_dev,
                        virtual_vram_gb=budget,
                        donor_device="cpu",
                        eject_models=False,
                    )
                    verify_outputs(model, vae, clip_vision, target_dev, split=split)
                finally:
                    mm.unload_all_models()
                try:
                    model, _clip, vae, clip_vision = unclip_dt2.override(
                        ckpt_name=ckpt_name,
                        compute_device=target_dev,
                        virtual_vram_gb=budget,
                        donor_device="cpu",
                        eject_models=False,
                    )
                    verify_outputs(model, vae, clip_vision, target_dev, split=split)
                finally:
                    mm.unload_all_models()
    print(f"Embedded CLIP_VISION checkpoint wrappers passed ({label})")


def check_upscale_model(path, nodes, folder_paths, mm):
    """Compare UpscaleModelLoaderMultiGPU execution across GPU and CPU placement."""
    import torch

    name = register_weight(path, "upscale_models", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["UpscaleModelLoaderMultiGPU"]()
    upscaler = nodes.NODE_CLASS_MAPPINGS["ImageUpscaleWithModel"]
    torch.manual_seed(42)
    sample = torch.rand(1, 32, 32, 3)
    outputs = {}
    for device in ("cuda:0", "cpu"):
        try:
            (upscale_model,) = loader.override(model_name=name, device=device)
            assert upscale_model.patcher.load_device == torch.device(device)
            (scaled,) = upscaler.EXECUTE_NORMALIZED(upscale_model, sample).args
            assert torch.isfinite(scaled).all()
            outputs[device] = scaled.cpu().float()
        finally:
            mm.unload_all_models()
    max_diff = (outputs["cuda:0"] - outputs["cpu"]).abs().max().item()
    assert max_diff < 1e-2, f"Upscale GPU/CPU diff too high: {max_diff}"
    print(
        f"UpscaleModelLoaderMultiGPU GPU/CPU parity passed ({path.name}, max_diff={max_diff:.6f})"
    )


def check_model_patch(path, nodes, folder_paths, mm):
    """Verify ModelPatchLoaderMultiGPU and DisTorch2 dynamic/CPU-donor placement."""
    import torch

    name = register_weight(path, "model_patches", folder_paths)
    std_loader = nodes.NODE_CLASS_MAPPINGS["ModelPatchLoaderMultiGPU"]()
    dt2_loader = nodes.NODE_CLASS_MAPPINGS["ModelPatchLoaderDisTorch2MultiGPU"]()
    try:
        (cpu_patch,) = std_loader.override(name=name, device="cpu")
        assert cpu_patch.load_device == torch.device("cpu") and not cpu_patch.is_dynamic()
        mm.unload_all_models()

        (dyn_patch,) = dt2_loader.override(
            name=name,
            compute_device="cuda:0",
            virtual_vram_gb=0.0,
            donor_device="cpu",
            eject_models=False,
        )
        assert dyn_patch.is_dynamic()
        mm.load_models_gpu([dyn_patch])
        assert dyn_patch.loaded_size() > 0
        mm.unload_all_models()

        (split_patch,) = dt2_loader.override(
            name=name,
            compute_device="cuda:0",
            virtual_vram_gb=1.0,
            donor_device="cpu",
            eject_models=False,
        )
        assert not split_patch.is_dynamic()
        mm.load_models_gpu([split_patch])
        devices = {p.device.type for p in split_patch.model.parameters()}
        assert devices == {"cuda", "cpu"}, devices
        print(
            f"ModelPatchLoader dynamic and 1.0 GiB CPU donor split passed "
            f"({path.name}, compute_bytes={split_patch.loaded_size()})"
        )
    finally:
        mm.unload_all_models()


def check_clip_family(spec: str, nodes, folder_paths, mm):
    """Test modern text encoder families across dynamic and fixed CPU donor placement."""
    import gc

    import torch

    if ":" not in spec:
        raise ValueError(f"--clip-probe expects TYPE:PATH, got {spec!r}")
    clip_type, raw_path = spec.split(":", 1)
    path = Path(raw_path)
    name = register_weight(path, "text_encoders", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["CLIPLoaderDisTorch2MultiGPU"]()
    reference = None
    for budget in (0.0, 1.0):
        try:
            (clip,) = loader.override(
                clip_name=name,
                type=clip_type,
                device="cuda:0",
                virtual_vram_gb=budget,
                donor_device="cpu",
                eject_models=False,
            )
            assert clip.patcher.is_dynamic() == (budget == 0.0)
            tokens = clip.tokenize("a ceramic teapot on a wooden table in warm morning sunlight")
            scheduled = clip.encode_from_tokens_scheduled(tokens)
            cond = scheduled[0][0].detach().cpu().float()
            assert torch.isfinite(cond).all()
            if budget > 0.0:
                param_devices = {p.device.type for p in clip.cond_stage_model.parameters()}
                assert "cuda" in param_devices and "cpu" in param_devices, param_devices
            if reference is None:
                reference = cond
            else:
                sim = torch.nn.functional.cosine_similarity(
                    reference.flatten().unsqueeze(0), cond.flatten().unsqueeze(0)
                ).item()
                assert sim > 0.99, f"{clip_type} cosine similarity {sim} below 0.99"
                print(
                    f"CLIP family {clip_type} ({path.name}) dynamic vs 1.0 GiB donor passed "
                    f"(shape={tuple(cond.shape)}, cos_sim={sim:.6f})"
                )
        finally:
            mm.unload_all_models()
            mm.reset_cast_buffers()
            gc.collect()
            mm.soft_empty_cache()


def check_modern_unet(path: Path, nodes, folder_paths, mm):
    """Test modern quantized/safetensor diffusion families across dynamic and CPU donor splits."""
    import gc

    import comfy.ops
    import torch
    from comfy_kitchen.tensor import QuantizedTensor

    name = register_weight(path, "diffusion_models", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["UNETLoaderDisTorch2MultiGPU"]()
    device = torch.device("cuda:0")
    dynamic_outputs: dict[str, torch.Tensor] = {}
    for budget, expert in ((0.0, "auto"), (1.0, "")):
        try:
            (model,) = loader.override(
                unet_name=name,
                weight_dtype="default",
                compute_device="cuda:0",
                donor_device="cpu",
                virtual_vram_gb=budget,
                expert_mode_allocations=expert,
                eject_models=False,
            )
            assert model.is_dynamic() == (budget == 0.0)
            mm.load_models_gpu([model], memory_required=2 * 1024**3)
            candidates = [
                (mod_name, mod)
                for mod_name, mod in model.model.named_modules()
                if (
                    isinstance(getattr(mod, "weight", None), QuantizedTensor)
                    or isinstance(mod, comfy.ops.manual_cast.Linear)
                )
                and getattr(mod, "weight", None) is not None
                and mod.weight.ndim == 2
            ]
            assert candidates, f"No 2D linear layers found in {path.name}"
            if budget == 0.0:
                selected = [candidates[0], candidates[-1]]
                for mod_name, mod in selected:
                    x = torch.ones(1, mod.weight.shape[1], device=device, dtype=torch.bfloat16)
                    out = mod(x).detach().cpu().float()
                    assert torch.isfinite(out).all()
                    dynamic_outputs[mod_name] = out
            else:
                by_dev = {}
                for mod_name, mod in candidates:
                    by_dev.setdefault(str(mod.weight.device), (mod_name, mod))
                assert {"cuda:0", "cpu"} <= by_dev.keys(), (path.name, list(by_dev.keys()))
                for dev_key in ("cuda:0", "cpu"):
                    mod_name, mod = by_dev[dev_key]
                    x = torch.ones(1, mod.weight.shape[1], device=device, dtype=torch.bfloat16)
                    out = mod(x).detach().cpu().float()
                    assert torch.isfinite(out).all()
                    if mod_name in dynamic_outputs:
                        torch.testing.assert_close(out, dynamic_outputs[mod_name])
                for mod_name, expected in dynamic_outputs.items():
                    mod = model.model.get_submodule(mod_name)
                    x = torch.ones(1, mod.weight.shape[1], device=device, dtype=torch.bfloat16)
                    out = mod(x).detach().cpu().float()
                    torch.testing.assert_close(out, expected)
                print(
                    f"Modern UNET {path.name} dynamic and 1.0 GiB CPU donor parity passed "
                    f"(compute_bytes={model.loaded_size()})"
                )
        finally:
            mm.unload_all_models()
            mm.reset_cast_buffers()
            gc.collect()
            mm.soft_empty_cache()


def check_kandinsky_sr2(sr_path: Path, vae_path: Path, nodes, folder_paths, mm):
    """Verify KandinskyImageSR2LoaderDisTorch2MultiGPU dynamic and CPU donor upscaling."""
    import gc

    import torch

    sr_name = register_weight(sr_path, "diffusion_models", folder_paths)
    vae_name = register_weight(vae_path, "vae", folder_paths)
    registry = nodes.NODE_CLASS_MAPPINGS
    loader = registry["KandinskyImageSR2LoaderDisTorch2MultiGPU"]()
    vae_loader = registry["VAELoaderMultiGPU"]()
    upscaler = registry["KandinskyImageSR2Upscale"]
    torch.manual_seed(17)
    image = torch.rand(1, 64, 64, 3)
    reference = None
    for budget, expert in ((0.0, "auto"), (1.0, "")):
        try:
            (vae,) = vae_loader.override(vae_name=vae_name, device="cuda:0")
            (model,) = loader.override(
                model_name=sr_name,
                compute_dtype="auto",
                fast_gelu_fusion=False,
                exact_mode=False,
                compute_device="cuda:0",
                virtual_vram_gb=budget,
                donor_device="cpu",
                expert_mode_allocations=expert,
                eject_models=False,
            )
            assert model.is_dynamic() == (budget == 0.0)
            (upscaled,) = upscaler.EXECUTE_NORMALIZED(
                image=image,
                model=model,
                vae=vae,
                upscale_factor="2",
                creativity=4,
                overlap=0.25,
                tile_batch_size=1,
                one_step_t_override="auto",
                vae_decode_mode="fast_pixel_blend",
            ).args
            out = upscaled.detach().cpu().float()
            assert out.shape == (1, 128, 128, 3) and torch.isfinite(out).all()
            if budget > 0.0:
                devices = {p.device.type for p in model.model.parameters()}
                assert devices == {"cuda", "cpu"}, devices
            if reference is None:
                reference = out
            else:
                max_diff = (reference - out).abs().max().item()
                assert max_diff < 1e-2, f"Kandinsky-ImageSR2 donor diff too high: {max_diff}"
                print(
                    f"KandinskyImageSR2LoaderDisTorch2MultiGPU dynamic vs 1.0 GiB donor passed "
                    f"({sr_path.name}, max_diff={max_diff:.6f})"
                )
        finally:
            mm.unload_all_models()
            mm.reset_cast_buffers()
            gc.collect()
            mm.soft_empty_cache()


if __name__ == "__main__":
    main()
