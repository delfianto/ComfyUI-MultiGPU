"""Import the fork against a real stable ComfyUI checkout and validate patched APIs."""

import argparse
import asyncio
import inspect
import sys
import tempfile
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
    args = parser.parse_args()
    donor = "cuda:1" if args.dual_gpu else "cpu" if args.cpu_donor else None
    if donor:
        check_transfers(2 if args.dual_gpu else 1)
    core = args.comfyui.resolve()
    sys.path.insert(0, str(core))
    # Keep CI CPU-only unless explicitly exercising a two-card installation.
    sys.argv = [str(core / "main.py")] + ([] if donor else ["--cpu"])
    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import comfy.model_patcher as mp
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
        "UNETLoaderDisTorch2MultiGPU",
        "CLIPLoaderDisTorch2MultiGPU",
        "CheckpointLoaderSimpleDisTorch2MultiGPU",
    }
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
    implementation = next(
        module
        for name, module in tuple(sys.modules.items())
        if name.endswith("ComfyUI-MultiGPU.src")
    )
    implementation.register_patched_safetensor_modelpatcher()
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
    # This must still delegate to core, despite registering DisTorch's patches.
    mm.load_models_gpu([])
    # Execute the annotated branch with real core patchers and tiny CPU weights.
    # Signatures alone cannot detect calls made on the wrong wrapper object.
    model = torch.nn.Linear(2, 2)
    setattr(model, "_distorch_v2_meta", {"full_allocation": "cpu,1#cpu", "eject_models": False})
    patcher = mp.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    mm.load_models_gpu([patcher], force_full_load=True)
    assert model.weight.device.type == "cpu"
    assert patcher.loaded_size() == sum(p.numel() * p.element_size() for p in model.parameters())
    assert patcher.partially_load(torch.device("cpu")) == 0
    mm.unload_all_models()
    if donor:
        import comfy.ops

        with torch.inference_mode():
            torch.manual_seed(123)
            layers = [comfy.ops.manual_cast.Linear(1024, 1024) for _ in range(4)]
            for layer in layers:
                torch.nn.init.eye_(layer.weight)
                torch.nn.init.constant_(layer.bias, 0.25)
            network = torch.nn.Sequential(*layers)
            inputs = torch.randn(2, 1024)
            expected = network(inputs)
            setattr(
                network,
                "_distorch_v2_meta",
                {"full_allocation": f"cuda:0,9mb;{donor},*#cuda:0", "eject_models": False},
            )
            compute = torch.device("cuda:0")
            distributed = mp.ModelPatcher(network, compute, torch.device("cpu"))
            mm.load_models_gpu([distributed])
            devices = [str(layer.weight.device) for layer in layers]
            assert set(devices) == {"cuda:0", donor}, devices
            compute_bytes = sum(
                p.numel() * p.element_size() for p in network.parameters() if p.device == compute
            )
            assert distributed.loaded_size() == compute_bytes
            assert distributed.partially_load(compute) == 0
            assert distributed.partially_unload(torch.device("cpu"), 1) == 0
            assert distributed.loaded_size() == compute_bytes
            torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
            mm.unload_all_models()
            assert distributed.loaded_size() == 0
            assert all(p.device.type == "cpu" for p in network.parameters())
            mm.load_models_gpu([distributed])
            assert distributed.loaded_size() == compute_bytes
            torch.testing.assert_close(network(inputs.to(compute)).cpu(), expected)
            mm.unload_all_models()
            print(f"Distributed forward pass matched CPU reference: {devices}")
    print(f"Stable API import passed: {len(required)} loader schemas and patched core signatures")


if __name__ == "__main__":
    main()
