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
        "--stress-cycles",
        type=int,
        default=0,
        help="Repeat checkpoint and H3 LoRA load/unload checks",
    )
    args = parser.parse_args()
    if args.stress_cycles < 0 or (
        args.stress_cycles and not (args.aimdo and args.checkpoint and args.h3_loras)
    ):
        parser.error(
            "Stress cycles require --aimdo, --checkpoint and --h3-loras and a nonnegative count"
        )
    if args.h3_loras and not args.h3_unet:
        parser.error("--h3-loras requires --h3-unet")
    if args.aimdo and not args.cpu_donor:
        parser.error("--aimdo requires --cpu-donor")
    if (args.h3_audio or args.h3_unet or args.checkpoint or args.vision) and not args.aimdo:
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
    import server
    import torch
    from app.assets.manager import NoAssets
    from comfy.cli_args import args as core_args
    from comfy.supported_models_base import BASE

    import nodes

    if not donor:
        assert mm.cpu_state == mm.CPUState.CPU, "Stable API audit must use CPU mode"
    required = {
        "CheckpointLoaderAdvancedMultiGPU",
        "CheckpointLoaderAdvancedDisTorch2MultiGPU",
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
    registry = nodes.NODE_CLASS_MAPPINGS
    for name in (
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
    ):
        if name not in registry:
            continue
        source = registry[name]
        schema = source.INPUT_TYPES()["required"]
        for suffix in ("MultiGPU", "DisTorch2MultiGPU"):
            wrapper = registry[name + suffix]
            assert wrapper.RETURN_TYPES == source.RETURN_TYPES, name
            inputs = wrapper.INPUT_TYPES()["required"]
            assert inputs.keys() == schema.keys(), name
            for field in ("type", "weight_dtype"):
                if field in schema:
                    assert inputs[field][0] == schema[field][0], (name, field)
        print(f"Native schema matched both wrappers for {name}")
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
        assert implementation._aimdo_device_ready(torch.device("cuda:0")) is True
        with torch.inference_mode():
            if args.checkpoint and not args.stress_cycles:
                check_checkpoint(args.checkpoint, nodes, folder_paths, mm)
            if args.vision:
                check_vision(args.vision, nodes, folder_paths, mm)
            if args.h3_audio:
                check_audio(args.h3_audio, nodes, folder_paths, mm, mp)
            if args.h3_unet:
                check_quantized(args.h3_unet, nodes, folder_paths, mm)
                if args.stress_cycles:
                    stress_lifecycle(args, nodes, folder_paths, mm)
                elif args.h3_loras:
                    check_lora_stack(args.h3_unet, args.h3_loras, nodes, folder_paths, mm)
        # Match the executor cleanup before AIMDO is torn down at process exit.
        mm.reset_cast_buffers()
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
    """Test vision encoders without a core reload factory."""
    import torch

    name = register_weight(path, "clip_vision", folder_paths)
    loader = nodes.NODE_CLASS_MAPPINGS["CLIPVisionLoaderDisTorch2MultiGPU"]()
    reference = None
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
            if reference is None:
                reference = embedding
            else:
                assert torch.nn.functional.cosine_similarity(reference, embedding).item() > 0.99
        finally:
            mm.unload_all_models()
    print("CLIP Vision dynamic, fixed and CPU embeddings passed")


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


if __name__ == "__main__":
    main()
