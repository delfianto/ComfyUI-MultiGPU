/**
 * Progressive disclosure & centralized MultiGPU Hardware Settings canvas sync.
 *
 * 1. Non-destructively hides inactive DisTorch2 sharding sliders when offload_mode
 *    is "auto" (preserving node.widgets indices for graphToPrompt()).
 * 2. When a MultiGPUDevicePlan ("MultiGPU Hardware Settings") node is active on the
 *    canvas with auto_sync_canvas = true, editing any role on the master card updates
 *    matching unpinned MultiGPU loaders in place with zero wires.
 * 3. Manually editing a device or offload widget on an individual loader automatically
 *    pins that node's local override (node.properties.mgpu_pin_local = true), with
 *    right-click context menu commands to pin, unpin, or reset overrides.
 */

const PLAN_NODE_TYPE = "MultiGPUDevicePlan";

const MULTI_ROLE_NODES = new Set([
    "CheckpointLoaderAdvancedMultiGPU",
    "DistributeModelDisTorch2",
    "CheckpointLoaderKJMultiGPU",
]);

const IGNORED_NODES = new Set([
    PLAN_NODE_TYPE,
    "DeviceSelectorMultiGPU",
    "UNetLoaderLP",
]);

const ROLE_BY_CLASS = {
    // UNet / Diffusion
    UNETLoaderMultiGPU: "unet",
    CheckpointLoaderSimpleMultiGPU: "unet",
    ImageOnlyCheckpointLoaderMultiGPU: "unet",
    unCLIPCheckpointLoaderMultiGPU: "unet",
    DiffusersLoaderMultiGPU: "unet",
    UnetLoaderGGUFMultiGPU: "unet",
    UnetLoaderGGUFAdvancedMultiGPU: "unet",
    DiffusionModelLoaderKJMultiGPU: "unet",
    GGUFLoaderKJMultiGPU: "unet",
    LTXVLoaderMultiGPU: "unet",
    CheckpointLoaderNF4MultiGPU: "unet",
    MMAudioModelLoaderMultiGPU: "unet",
    MMAudioSamplerMultiGPU: "unet",
    WanVideoModelLoaderMultiGPU: "unet",
    WanVideoSamplerMultiGPU: "unet",
    WanVideoBlockSwapMultiGPU: "unet",
    // CLIP / Text Encoders / VLMs
    CLIPLoaderMultiGPU: "clip",
    DualCLIPLoaderMultiGPU: "clip",
    TripleCLIPLoaderMultiGPU: "clip",
    QuadrupleCLIPLoaderMultiGPU: "clip",
    LTXAVTextEncoderLoaderMultiGPU: "clip",
    CLIPLoaderGGUFMultiGPU: "clip",
    DualCLIPLoaderGGUFMultiGPU: "clip",
    TripleCLIPLoaderGGUFMultiGPU: "clip",
    QuadrupleCLIPLoaderGGUFMultiGPU: "clip",
    llama_cpp_model_loaderMultiGPU: "clip",
    Florence2ModelLoaderMultiGPU: "clip",
    DownloadAndLoadFlorence2ModelMultiGPU: "clip",
    LoadWanVideoT5TextEncoderMultiGPU: "clip",
    LoadWanVideoClipTextEncoderMultiGPU: "clip",
    WanVideoTextEncodeMultiGPU: "clip",
    WanVideoTextEncodeCachedMultiGPU: "clip",
    WanVideoTextEncodeSingleMultiGPU: "clip",
    // Image, Video & Audio VAEs
    VAELoaderMultiGPU: "vae",
    LTXVAudioVAELoaderMultiGPU: "vae",
    VAEUtils_CustomVAELoaderMultiGPU: "vae",
    VAELoaderKJMultiGPU: "vae",
    WanVideoVAELoaderMultiGPU: "vae",
    WanVideoTinyVAELoaderMultiGPU: "vae",
    WanVideoEncodeMultiGPU: "vae",
    WanVideoDecodeMultiGPU: "vae",
    WanVideoImageToVideoEncodeMultiGPU: "vae",
    WanVideoVACEEncodeMultiGPU: "vae",
};

const PLACEMENT_WIDGET_NAMES = new Set([
    "device",
    "compute_device",
    "load_device",
    "offload_mode",
    "virtual_vram_gb",
    "donor_device",
    "expert_mode_allocations",
    "eject_models",
    "lora_mode",
    "unet_device",
    "unet_offload_mode",
    "unet_virtual_vram_gb",
    "unet_donor_device",
    "unet_expert_mode_allocations",
    "clip_device",
    "clip_offload_mode",
    "clip_virtual_vram_gb",
    "clip_donor_device",
    "clip_expert_mode_allocations",
    "vae_device",
    "vae_offload_mode",
    "vae_virtual_vram_gb",
    "vae_donor_device",
    "vae_expert_mode_allocations",
]);

let _syncDepth = 0;

function resolveComfyApp() {
    if (typeof window !== "undefined" && window.comfyAPI?.app?.app) {
        return Promise.resolve(window.comfyAPI.app.app);
    }
    return import("../../scripts/app.js").then((mod) => mod.app);
}

function getNodeClass(node) {
    return node?.comfyClass || node?.type || "";
}

function classifyMultiGPUNode(node) {
    const cls = getNodeClass(node);
    if (!cls || IGNORED_NODES.has(cls)) return null;
    if (MULTI_ROLE_NODES.has(cls)) return "checkpoint";
    if (Object.prototype.hasOwnProperty.call(ROLE_BY_CLASS, cls)) {
        return ROLE_BY_CLASS[cls];
    }
    if (cls.endsWith("MultiGPU")) return "aux";
    return null;
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name) ?? null;
}

function setWidgetValueSafe(node, name, nextValue) {
    const widget = findWidget(node, name);
    if (!widget || nextValue === undefined) return false;
    const allowed = widget.options?.values;
    if (Array.isArray(allowed) && !allowed.includes(nextValue)) {
        return false;
    }
    if (widget.value === nextValue) return false;
    widget.value = nextValue;
    return true;
}

function setWidgetVisible(widget, visible) {
    if (!widget) return false;
    if (!Object.prototype.hasOwnProperty.call(widget, "_mgpuHasOrigComputeSize")) {
        widget._mgpuHasOrigComputeSize = Object.prototype.hasOwnProperty.call(
            widget,
            "computeSize"
        );
        widget._mgpuOrigComputeSize = widget.computeSize;
    }
    const changed = Boolean(widget.hidden) !== !visible;
    widget.hidden = !visible;
    if (widget.element) {
        widget.element.hidden = !visible;
        if (widget.element.style) {
            widget.element.style.display = visible ? "" : "none";
        }
    }
    if (visible) {
        if (widget._mgpuHasOrigComputeSize) {
            widget.computeSize = widget._mgpuOrigComputeSize;
        } else {
            delete widget.computeSize;
        }
    } else {
        widget.computeSize = () => [0, -4];
    }
    return changed;
}

function refitNodeHeight(node, app) {
    if (typeof node.computeSize !== "function" || typeof node.setSize !== "function") {
        return;
    }
    const computed = node.computeSize();
    const width = Math.max(node.size?.[0] ?? 0, computed[0]);
    node.setSize([width, computed[1]]);
    app?.graph?.setDirtyCanvas?.(true, true);
}

function updateSingleComponentVisibility(node, app) {
    const modeWidget = findWidget(node, "offload_mode");
    if (!modeWidget) return;
    const mode = modeWidget.value || "auto";
    const showVirtual = mode === "virtual_vram";
    const showExpert = mode === "expert";
    const showShared = mode !== "auto";

    let changed = false;
    changed = setWidgetVisible(findWidget(node, "virtual_vram_gb"), showVirtual) || changed;
    changed = setWidgetVisible(findWidget(node, "donor_device"), showVirtual) || changed;
    changed = setWidgetVisible(findWidget(node, "expert_mode_allocations"), showExpert) || changed;
    changed = setWidgetVisible(findWidget(node, "eject_models"), showShared) || changed;
    changed = setWidgetVisible(findWidget(node, "lora_mode"), showShared) || changed;

    if (changed) {
        refitNodeHeight(node, app);
    }
}

function updateMultiRoleVisibility(node, app) {
    const prefixes = ["unet", "clip", "vae"].filter((p) =>
        Boolean(findWidget(node, `${p}_offload_mode`))
    );
    if (!prefixes.length) return;

    let anySharded = false;
    let changed = false;
    for (const prefix of prefixes) {
        const mode = findWidget(node, `${prefix}_offload_mode`)?.value || "auto";
        if (mode !== "auto") anySharded = true;
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_virtual_vram_gb`),
                mode === "virtual_vram"
            ) || changed;
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_donor_device`),
                mode === "virtual_vram"
            ) || changed;
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_expert_mode_allocations`),
                mode === "expert"
            ) || changed;
    }

    changed = setWidgetVisible(findWidget(node, "high_precision_loras"), anySharded) || changed;
    changed = setWidgetVisible(findWidget(node, "eject_models"), anySharded) || changed;
    changed = setWidgetVisible(findWidget(node, "lora_mode"), anySharded) || changed;

    if (changed) {
        refitNodeHeight(node, app);
    }
}

function refreshNodeDisclosure(node, app) {
    if (findWidget(node, "offload_mode")) {
        updateSingleComponentVisibility(node, app);
    } else if (
        findWidget(node, "unet_offload_mode") ||
        findWidget(node, "clip_offload_mode") ||
        findWidget(node, "vae_offload_mode")
    ) {
        updateMultiRoleVisibility(node, app);
    }
}

function readPlanSettings(planNode) {
    const val = (name, fallback) => findWidget(planNode, name)?.value ?? fallback;
    return {
        autoSync: Boolean(val("auto_sync_canvas", true)),
        eject_models: Boolean(val("eject_models", false)),
        lora_mode: val("lora_mode", "auto"),
        roles: {
            unet: {
                device: val("unet_device", "cuda:0"),
                offload_mode: val("unet_offload_mode", "auto"),
                virtual_vram_gb: val("unet_virtual_vram_gb", 0.0),
                donor_device: val("unet_donor_device", "cpu"),
                expert_mode_allocations: val("unet_expert_mode_allocations", ""),
            },
            clip: {
                device: val("clip_device", "cuda:0"),
                offload_mode: val("clip_offload_mode", "auto"),
                virtual_vram_gb: val("clip_virtual_vram_gb", 0.0),
                donor_device: val("clip_donor_device", "cpu"),
                expert_mode_allocations: val("clip_expert_mode_allocations", ""),
            },
            vae: {
                device: val("vae_device", "cuda:0"),
                offload_mode: val("vae_offload_mode", "auto"),
                virtual_vram_gb: val("vae_virtual_vram_gb", 0.0),
                donor_device: val("vae_donor_device", "cpu"),
                expert_mode_allocations: val("vae_expert_mode_allocations", ""),
            },
            aux: {
                device: val("aux_device", "cuda:0"),
                offload_mode: "auto",
                virtual_vram_gb: 0.0,
                donor_device: "cpu",
                expert_mode_allocations: "",
            },
        },
    };
}

function findActivePlanNode(app) {
    const nodes = app?.graph?._nodes;
    if (!Array.isArray(nodes)) return null;
    for (const candidate of nodes) {
        if (getNodeClass(candidate) !== PLAN_NODE_TYPE) continue;
        if (candidate.mode === 2 || candidate.mode === 4) continue;
        const autoWidget = findWidget(candidate, "auto_sync_canvas");
        if (!autoWidget || autoWidget.value !== false) {
            return candidate;
        }
    }
    return null;
}

function applyPlanToTargetNode(targetNode, plan, app, { force = false } = {}) {
    const role = classifyMultiGPUNode(targetNode);
    if (!role) return false;
    if (!force && targetNode.properties?.mgpu_pin_local) return false;

    let changed = false;
    _syncDepth += 1;
    try {
        if (role === "checkpoint") {
            const u = plan.roles.unet;
            const c = plan.roles.clip;
            const v = plan.roles.vae;

            changed = setWidgetValueSafe(targetNode, "unet_device", u.device) || changed;
            changed = setWidgetValueSafe(targetNode, "device", u.device) || changed;
            changed = setWidgetValueSafe(targetNode, "compute_device", u.device) || changed;
            changed = setWidgetValueSafe(targetNode, "clip_device", c.device) || changed;
            changed = setWidgetValueSafe(targetNode, "vae_device", v.device) || changed;

            if (findWidget(targetNode, "unet_offload_mode")) {
                for (const [prefix, cfg] of [
                    ["unet", u],
                    ["clip", c],
                    ["vae", v],
                ]) {
                    changed =
                        setWidgetValueSafe(targetNode, `${prefix}_offload_mode`, cfg.offload_mode) ||
                        changed;
                    changed =
                        setWidgetValueSafe(
                            targetNode,
                            `${prefix}_virtual_vram_gb`,
                            cfg.virtual_vram_gb
                        ) || changed;
                    changed =
                        setWidgetValueSafe(targetNode, `${prefix}_donor_device`, cfg.donor_device) ||
                        changed;
                    changed =
                        setWidgetValueSafe(
                            targetNode,
                            `${prefix}_expert_mode_allocations`,
                            cfg.expert_mode_allocations
                        ) || changed;
                }
            } else if (findWidget(targetNode, "offload_mode")) {
                changed = setWidgetValueSafe(targetNode, "offload_mode", u.offload_mode) || changed;
                changed =
                    setWidgetValueSafe(targetNode, "virtual_vram_gb", u.virtual_vram_gb) || changed;
                changed = setWidgetValueSafe(targetNode, "donor_device", u.donor_device) || changed;
                changed =
                    setWidgetValueSafe(
                        targetNode,
                        "expert_mode_allocations",
                        u.expert_mode_allocations
                    ) || changed;
            }
            changed = setWidgetValueSafe(targetNode, "eject_models", plan.eject_models) || changed;
            changed = setWidgetValueSafe(targetNode, "lora_mode", plan.lora_mode) || changed;
        } else {
            const cfg = plan.roles[role];
            if (!cfg) return false;
            for (const devKey of ["device", "compute_device", "load_device"]) {
                changed = setWidgetValueSafe(targetNode, devKey, cfg.device) || changed;
            }
            changed = setWidgetValueSafe(targetNode, "offload_mode", cfg.offload_mode) || changed;
            changed =
                setWidgetValueSafe(targetNode, "virtual_vram_gb", cfg.virtual_vram_gb) || changed;
            changed = setWidgetValueSafe(targetNode, "donor_device", cfg.donor_device) || changed;
            changed =
                setWidgetValueSafe(
                    targetNode,
                    "expert_mode_allocations",
                    cfg.expert_mode_allocations
                ) || changed;
            changed = setWidgetValueSafe(targetNode, "eject_models", plan.eject_models) || changed;
            changed = setWidgetValueSafe(targetNode, "lora_mode", plan.lora_mode) || changed;
        }

        if (changed) {
            refreshNodeDisclosure(targetNode, app);
            app?.graph?.setDirtyCanvas?.(true, true);
        }
    } finally {
        _syncDepth -= 1;
    }
    return changed;
}

function syncCanvasFromPlan(planNode, app, { resetPins = false } = {}) {
    const nodes = app?.graph?._nodes;
    if (!Array.isArray(nodes)) return;
    const plan = readPlanSettings(planNode);
    for (const target of nodes) {
        if (target === planNode) continue;
        if (resetPins && target.properties?.mgpu_pin_local) {
            target.properties.mgpu_pin_local = false;
        }
        applyPlanToTargetNode(target, plan, app, { force: resetPins });
    }
    app?.graph?.setDirtyCanvas?.(true, true);
}

function hookWidgetCallback(widget, onAfterChange) {
    if (!widget || widget._mgpuCallbackHooked) return;
    const prevCallback = widget.callback;
    widget.callback = function (...args) {
        const res = prevCallback?.apply(this, args);
        onAfterChange(widget);
        return res;
    };
    widget._mgpuCallbackHooked = true;
}

function attachPlanNodeBehavior(planNode, app) {
    for (const widget of planNode.widgets || []) {
        hookWidgetCallback(widget, () => {
            refreshNodeDisclosure(planNode, app);
            if (_syncDepth === 0 && !app?.configuringGraph) {
                const plan = readPlanSettings(planNode);
                if (plan.autoSync) {
                    syncCanvasFromPlan(planNode, app);
                }
            }
        });
    }

    const prevMenu = planNode.getExtraMenuOptions;
    planNode.getExtraMenuOptions = function (canvas, options) {
        const res = prevMenu?.apply(this, [canvas, options]);
        options.push(
            null,
            {
                content: "MultiGPU: Sync Unpinned Nodes Now",
                callback: () => syncCanvasFromPlan(planNode, app, { resetPins: false }),
            },
            {
                content: "MultiGPU: Reset Local Overrides & Sync All",
                callback: () => syncCanvasFromPlan(planNode, app, { resetPins: true }),
            }
        );
        return res;
    };

    if (!app?.configuringGraph) {
        queueMicrotask(() => {
            if (!app?.configuringGraph && readPlanSettings(planNode).autoSync) {
                syncCanvasFromPlan(planNode, app);
            }
        });
    }
}

function attachTargetLoaderBehavior(node, app) {
    const role = classifyMultiGPUNode(node);
    if (!role) return;
    node.properties = node.properties || {};

    for (const widget of node.widgets || []) {
        if (!PLACEMENT_WIDGET_NAMES.has(widget.name)) continue;
        hookWidgetCallback(widget, () => {
            refreshNodeDisclosure(node, app);
            if (_syncDepth === 0 && !app?.configuringGraph && findActivePlanNode(app)) {
                node.properties.mgpu_pin_local = true;
            }
        });
    }

    const prevMenu = node.getExtraMenuOptions;
    node.getExtraMenuOptions = function (canvas, options) {
        const res = prevMenu?.apply(this, [canvas, options]);
        const pinned = Boolean(node.properties?.mgpu_pin_local);
        options.push(null, {
            content: pinned
                ? "MultiGPU: Unpin Local Override (Follow Hardware Settings)"
                : "MultiGPU: Pin Local Override (Ignore Hardware Settings)",
            callback: () => {
                node.properties.mgpu_pin_local = !pinned;
                if (pinned) {
                    const activePlan = findActivePlanNode(app);
                    if (activePlan) {
                        applyPlanToTargetNode(node, readPlanSettings(activePlan), app, {
                            force: true,
                        });
                    }
                }
                app?.graph?.setDirtyCanvas?.(true, true);
            },
        });
        return res;
    };

    if (!app?.configuringGraph) {
        queueMicrotask(() => {
            if (!app?.configuringGraph && !node.properties?.mgpu_pin_local) {
                const activePlan = findActivePlanNode(app);
                if (activePlan) {
                    applyPlanToTargetNode(node, readPlanSettings(activePlan), app);
                }
            }
        });
    }
}

function attachMultiGPUNodeUI(node, app) {
    const prevConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const res = prevConfigure?.apply(this, args);
        refreshNodeDisclosure(node, app);
        return res;
    };
    refreshNodeDisclosure(node, app);

    if (getNodeClass(node) === PLAN_NODE_TYPE) {
        attachPlanNodeBehavior(node, app);
    } else {
        attachTargetLoaderBehavior(node, app);
    }
}

resolveComfyApp().then((app) => {
    if (!app?.registerExtension) return;
    app.registerExtension({
        name: "ComfyUI.MultiGPU.ProgressiveUI",
        nodeCreated(node) {
            attachMultiGPUNodeUI(node, app);
        },
    });
});
