/**
 * Sectioned layout, progressive disclosure, click-to-fold hardware drawers,
 * and centralized MultiGPU canvas sync.
 *
 * - Non-serialized section header widgets (`serialize: false` + `options: { serialize: false }`)
 *   add clean vertical breathing gaps, subtle pill headers, live `device · mode`
 *   badges, and click-to-fold hardware rows without altering `widgets_values`
 *   or `graphToPrompt()`.
 * - Collapses inactive DisTorch2 sharding sliders and unused multi-CLIP slots
 *   inline inside each section (`widget.hidden = true`, `computeSize = () => [0, -4]`).
 * - Syncs unpinned MultiGPU nodes across the canvas from `UNETLoaderPipelineMultiGPU`
 *   or `MultiGPUDevicePlan` when `auto_sync_canvas = true`; editing any individual
 *   loader directly pins its local override (`node.properties.mgpu_pin_local = true`).
 */

const PLAN_NODE_TYPE = "MultiGPUDevicePlan";
const PIPELINE_NODE_TYPE = "UNETLoaderPipelineMultiGPU";
const PLAN_SOURCE_TYPES = new Set([PLAN_NODE_TYPE, PIPELINE_NODE_TYPE]);

const MULTI_ROLE_NODES = new Set([
    "CheckpointLoaderAdvancedMultiGPU",
    "DistributeModelDisTorch2",
    "CheckpointLoaderKJMultiGPU",
]);

const IGNORED_NODES = new Set([
    PLAN_NODE_TYPE,
    PIPELINE_NODE_TYPE,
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

/**
 * Declarative visual section layouts for multi-section MultiGPU cards.
 * Each entry inserts a non-serialized divider + top gap right before `before`,
 * and optionally folds `foldWidgets` when the header bar is clicked.
 */
const SECTION_LAYOUTS = {
    UNETLoaderPipelineMultiGPU: [
        {
            id: "weight",
            title: "WEIGHT · DIFFUSION",
            before: "unet_name",
            topGap: 4,
            deviceWidget: "unet_device",
            modeWidget: "unet_offload_mode",
            foldWidgets: [
                "unet_device",
                "unet_offload_mode",
                "unet_virtual_vram_gb",
                "unet_donor_device",
                "unet_expert_mode_allocations",
            ],
        },
        {
            id: "clip",
            title: "TEXT ENCODER · CLIP",
            before: "encoder_count",
            topGap: 12,
            deviceWidget: "clip_device",
            modeWidget: "clip_offload_mode",
            foldWidgets: [
                "clip_device",
                "clip_offload_mode",
                "clip_virtual_vram_gb",
                "clip_donor_device",
                "clip_expert_mode_allocations",
            ],
        },
        {
            id: "vae",
            title: "VAE · DECODER",
            before: "vae_name",
            topGap: 12,
            deviceWidget: "vae_device",
            modeWidget: "vae_offload_mode",
            foldWidgets: [
                "vae_device",
                "vae_offload_mode",
                "vae_virtual_vram_gb",
                "vae_donor_device",
                "vae_expert_mode_allocations",
            ],
        },
        {
            id: "sync",
            title: "SYNC & AUXILIARY",
            before: "auto_sync_canvas",
            topGap: 12,
            deviceWidget: "aux_device",
            modeWidget: null,
            foldWidgets: ["auto_sync_canvas", "aux_device", "eject_models", "lora_mode"],
        },
    ],
    MultiGPUDevicePlan: [
        {
            id: "sync",
            title: "SYNC SETTINGS",
            before: "auto_sync_canvas",
            topGap: 4,
            deviceWidget: null,
            modeWidget: null,
            foldWidgets: [],
        },
        {
            id: "unet",
            title: "WEIGHT · DIFFUSION",
            before: "unet_device",
            topGap: 10,
            deviceWidget: "unet_device",
            modeWidget: "unet_offload_mode",
            foldWidgets: [
                "unet_device",
                "unet_offload_mode",
                "unet_virtual_vram_gb",
                "unet_donor_device",
                "unet_expert_mode_allocations",
            ],
        },
        {
            id: "clip",
            title: "TEXT ENCODER · CLIP",
            before: "clip_device",
            topGap: 10,
            deviceWidget: "clip_device",
            modeWidget: "clip_offload_mode",
            foldWidgets: [
                "clip_device",
                "clip_offload_mode",
                "clip_virtual_vram_gb",
                "clip_donor_device",
                "clip_expert_mode_allocations",
            ],
        },
        {
            id: "vae",
            title: "VAE · DECODER",
            before: "vae_device",
            topGap: 10,
            deviceWidget: "vae_device",
            modeWidget: "vae_offload_mode",
            foldWidgets: [
                "vae_device",
                "vae_offload_mode",
                "vae_virtual_vram_gb",
                "vae_donor_device",
                "vae_expert_mode_allocations",
            ],
        },
        {
            id: "aux",
            title: "AUXILIARY · DETECTORS & VISION",
            before: "aux_device",
            topGap: 10,
            deviceWidget: "aux_device",
            modeWidget: null,
            foldWidgets: ["aux_device"],
        },
    ],
    DistributeModelDisTorch2: [
        {
            id: "unet",
            title: "WEIGHT · MODEL",
            before: "device",
            topGap: 4,
            deviceWidget: "device",
            modeWidget: "unet_offload_mode",
            foldWidgets: [],
        },
        {
            id: "clip",
            title: "TEXT ENCODER · CLIP",
            before: "clip_device",
            topGap: 10,
            deviceWidget: "clip_device",
            modeWidget: "clip_offload_mode",
            foldWidgets: [],
        },
        {
            id: "vae",
            title: "VAE · DECODER",
            before: "vae_device",
            topGap: 10,
            deviceWidget: "vae_device",
            modeWidget: "vae_offload_mode",
            foldWidgets: [],
        },
    ],
    CheckpointLoaderAdvancedMultiGPU: [
        {
            id: "ckpt",
            title: "CHECKPOINT",
            before: "ckpt_name",
            topGap: 4,
            deviceWidget: null,
            modeWidget: null,
            foldWidgets: [],
        },
        {
            id: "hw",
            title: "DEVICE & OFFLOAD",
            before: "unet_device",
            topGap: 10,
            deviceWidget: "unet_device",
            modeWidget: "unet_offload_mode",
            foldWidgets: [
                "unet_device",
                "clip_device",
                "vae_device",
                "unet_offload_mode",
                "unet_virtual_vram_gb",
                "unet_donor_device",
                "unet_expert_mode_allocations",
                "clip_offload_mode",
                "clip_virtual_vram_gb",
                "clip_donor_device",
                "clip_expert_mode_allocations",
                "high_precision_loras",
                "eject_models",
                "lora_mode",
            ],
        },
    ],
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

function isPlanSourceNode(node) {
    return PLAN_SOURCE_TYPES.has(getNodeClass(node));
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

function isSectionFolded(node, sectionId) {
    return Boolean(node?.properties?.mgpu_folded_sections?.[sectionId]);
}

function toggleSectionFold(node, sectionId, app) {
    node.properties = node.properties || {};
    const map = { ...(node.properties.mgpu_folded_sections || {}) };
    map[sectionId] = !map[sectionId];
    node.properties.mgpu_folded_sections = map;
    refreshNodeDisclosure(node, app);
    app?.graph?.setDirtyCanvas?.(true, true);
}

function drawRoundedRect(ctx, x, y, w, h, r) {
    if (typeof ctx.roundRect === "function") {
        ctx.beginPath();
        ctx.roundRect(x, y, w, h, r);
        return;
    }
    ctx.beginPath();
    ctx.rect(x, y, w, h);
}

function createSectionHeaderWidget(node, spec, app) {
    const rowHeight = 22 + (spec.topGap || 0);
    const foldable = Array.isArray(spec.foldWidgets) && spec.foldWidgets.length > 0;
    return {
        name: `__mgpu_section_${spec.id}`,
        type: "mgpu_section",
        value: null,
        serialize: false,
        options: { serialize: false },
        computeSize(width) {
            return [width, rowHeight];
        },
        draw(ctx, targetNode, widgetWidth, y, _h, lowQuality) {
            if (lowQuality) return;
            const margin = 12;
            const barY = y + (spec.topGap || 0);
            const barH = 20;
            const barW = Math.max(80, widgetWidth - margin * 2);
            const folded = foldable && isSectionFolded(targetNode, spec.id);

            ctx.save();
            // Subtle pill backdrop separating sections cleanly
            drawRoundedRect(ctx, margin, barY, barW, barH, 5);
            ctx.fillStyle = "rgba(130, 175, 215, 0.11)";
            ctx.fill();
            ctx.strokeStyle = "rgba(145, 190, 230, 0.22)";
            ctx.lineWidth = 1;
            ctx.stroke();

            // Left accent bar
            drawRoundedRect(ctx, margin + 1, barY + 3, 3, barH - 6, 1.5);
            ctx.fillStyle = "rgba(110, 185, 245, 0.85)";
            ctx.fill();

            // Section title
            ctx.font = "600 10.5px Inter, system-ui, sans-serif";
            ctx.fillStyle = "rgba(225, 236, 245, 0.92)";
            ctx.textBaseline = "middle";
            ctx.textAlign = "left";
            const chevron = foldable ? (folded ? "▸ " : "▾ ") : "";
            ctx.fillText(`${chevron}${spec.title}`, margin + 10, barY + barH / 2 + 0.5);

            // Right-aligned live hardware summary chip (e.g. "cuda:0 · auto")
            const devVal = spec.deviceWidget ? findWidget(targetNode, spec.deviceWidget)?.value : null;
            const modeVal = spec.modeWidget ? findWidget(targetNode, spec.modeWidget)?.value : null;
            if (devVal) {
                const badge =
                    modeVal && modeVal !== "auto"
                        ? `${devVal} · ${modeVal === "virtual_vram" ? "vvram" : modeVal}`
                        : folded && modeVal
                          ? `${devVal} · ${modeVal}`
                          : `${devVal}`;
                ctx.font = "500 10px JetBrains Mono, monospace, sans-serif";
                ctx.fillStyle =
                    modeVal && modeVal !== "auto"
                        ? "rgba(135, 225, 185, 0.95)"
                        : "rgba(175, 200, 220, 0.82)";
                ctx.textAlign = "right";
                ctx.fillText(badge, margin + barW - 8, barY + barH / 2 + 0.5);
            }
            ctx.restore();
        },
        mouse(event, _pos, targetNode) {
            if (!foldable) return false;
            if (event?.type === "pointerdown" || event?.type === "mousedown") {
                toggleSectionFold(targetNode, spec.id, app);
                return true;
            }
            return false;
        },
    };
}

function installSectionHeaders(node, app) {
    const cls = getNodeClass(node);
    const layout = SECTION_LAYOUTS[cls];
    if (!layout || !Array.isArray(node.widgets) || node._mgpuSectionsInstalled) {
        return;
    }
    for (const spec of layout) {
        const idx = node.widgets.findIndex((w) => w.name === spec.before);
        if (idx !== -1) {
            node.widgets.splice(idx, 0, createSectionHeaderWidget(node, spec, app));
        }
    }
    node._mgpuSectionsInstalled = true;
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
    const minWidth = getNodeClass(node) === PIPELINE_NODE_TYPE ? 400 : 0;
    const width = Math.max(node.size?.[0] ?? 0, computed[0], minWidth);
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

function updatePipelineLoaderVisibility(node, app) {
    const unetName = String(findWidget(node, "unet_name")?.value || "");
    const isGgufUnet = unetName.toLowerCase().endsWith(".gguf");
    const unetActive = unetName !== "none";
    const weightFolded = isSectionFolded(node, "weight");
    const uMode = findWidget(node, "unet_offload_mode")?.value || "auto";

    const encCountRaw = String(findWidget(node, "encoder_count")?.value || "1");
    const encActive = encCountRaw !== "none";
    const encCount = encActive ? Number.parseInt(encCountRaw, 10) || 1 : 0;
    const clipFolded = isSectionFolded(node, "clip");
    const cMode = findWidget(node, "clip_offload_mode")?.value || "auto";

    const vaeName = String(findWidget(node, "vae_name")?.value || "none");
    const vaeActive = vaeName !== "none";
    const vaeFolded = isSectionFolded(node, "vae");
    const vMode = findWidget(node, "vae_offload_mode")?.value || "auto";

    const syncFolded = isSectionFolded(node, "sync");
    const anySharded =
        (unetActive && uMode !== "auto") ||
        (encActive && cMode !== "auto") ||
        (vaeActive && vMode !== "auto");
    const anyLoraSharded =
        (unetActive && uMode !== "auto") || (encActive && cMode !== "auto");

    let changed = false;

    // 1. Weight section
    changed =
        setWidgetVisible(findWidget(node, "weight_dtype"), unetActive && !isGgufUnet) || changed;
    changed =
        setWidgetVisible(findWidget(node, "unet_device"), unetActive && !weightFolded) || changed;
    changed =
        setWidgetVisible(findWidget(node, "unet_offload_mode"), unetActive && !weightFolded) ||
        changed;
    changed =
        setWidgetVisible(
            findWidget(node, "unet_virtual_vram_gb"),
            unetActive && !weightFolded && uMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "unet_donor_device"),
            unetActive && !weightFolded && uMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "unet_expert_mode_allocations"),
            unetActive && !weightFolded && uMode === "expert"
        ) || changed;

    // 2. Text Encoder section
    changed = setWidgetVisible(findWidget(node, "clip_name"), encCount >= 1) || changed;
    changed = setWidgetVisible(findWidget(node, "clip_name2"), encCount >= 2) || changed;
    changed = setWidgetVisible(findWidget(node, "clip_name3"), encCount >= 3) || changed;
    changed = setWidgetVisible(findWidget(node, "clip_name4"), encCount >= 4) || changed;
    changed =
        setWidgetVisible(findWidget(node, "type"), encCount === 1 || encCount === 2) || changed;
    changed =
        setWidgetVisible(findWidget(node, "clip_device"), encActive && !clipFolded) || changed;
    changed =
        setWidgetVisible(findWidget(node, "clip_offload_mode"), encActive && !clipFolded) ||
        changed;
    changed =
        setWidgetVisible(
            findWidget(node, "clip_virtual_vram_gb"),
            encActive && !clipFolded && cMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "clip_donor_device"),
            encActive && !clipFolded && cMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "clip_expert_mode_allocations"),
            encActive && !clipFolded && cMode === "expert"
        ) || changed;

    // 3. VAE section
    changed = setWidgetVisible(findWidget(node, "vae_device"), vaeActive && !vaeFolded) || changed;
    changed =
        setWidgetVisible(findWidget(node, "vae_offload_mode"), vaeActive && !vaeFolded) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "vae_virtual_vram_gb"),
            vaeActive && !vaeFolded && vMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "vae_donor_device"),
            vaeActive && !vaeFolded && vMode === "virtual_vram"
        ) || changed;
    changed =
        setWidgetVisible(
            findWidget(node, "vae_expert_mode_allocations"),
            vaeActive && !vaeFolded && vMode === "expert"
        ) || changed;

    // 4. Sync & Auxiliary section
    changed = setWidgetVisible(findWidget(node, "auto_sync_canvas"), !syncFolded) || changed;
    changed = setWidgetVisible(findWidget(node, "aux_device"), !syncFolded) || changed;
    changed =
        setWidgetVisible(findWidget(node, "eject_models"), !syncFolded && anySharded) || changed;
    changed =
        setWidgetVisible(findWidget(node, "lora_mode"), !syncFolded && anyLoraSharded) || changed;

    if (changed) {
        refitNodeHeight(node, app);
    }
}

function updateMultiRoleVisibility(node, app) {
    const prefixes = ["unet", "clip", "vae"].filter((p) =>
        Boolean(findWidget(node, `${p}_offload_mode`))
    );
    if (!prefixes.length) return;

    const hwFolded =
        getNodeClass(node) === "CheckpointLoaderAdvancedMultiGPU" && isSectionFolded(node, "hw");
    let anySharded = false;
    let changed = false;

    if (getNodeClass(node) === "CheckpointLoaderAdvancedMultiGPU") {
        for (const devKey of ["unet_device", "clip_device", "vae_device"]) {
            changed = setWidgetVisible(findWidget(node, devKey), !hwFolded) || changed;
        }
        changed = setWidgetVisible(findWidget(node, "unet_offload_mode"), !hwFolded) || changed;
        changed = setWidgetVisible(findWidget(node, "clip_offload_mode"), !hwFolded) || changed;
    }

    for (const prefix of prefixes) {
        const folded = hwFolded || isSectionFolded(node, prefix);
        const mode = findWidget(node, `${prefix}_offload_mode`)?.value || "auto";
        if (mode !== "auto") anySharded = true;

        if (getNodeClass(node) === PLAN_NODE_TYPE) {
            changed =
                setWidgetVisible(findWidget(node, `${prefix}_device`), !folded) || changed;
            changed =
                setWidgetVisible(findWidget(node, `${prefix}_offload_mode`), !folded) || changed;
        }
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_virtual_vram_gb`),
                !folded && mode === "virtual_vram"
            ) || changed;
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_donor_device`),
                !folded && mode === "virtual_vram"
            ) || changed;
        changed =
            setWidgetVisible(
                findWidget(node, `${prefix}_expert_mode_allocations`),
                !folded && mode === "expert"
            ) || changed;
    }

    if (getNodeClass(node) === PLAN_NODE_TYPE) {
        changed =
            setWidgetVisible(findWidget(node, "aux_device"), !isSectionFolded(node, "aux")) ||
            changed;
    }

    changed =
        setWidgetVisible(findWidget(node, "high_precision_loras"), !hwFolded && anySharded) ||
        changed;
    changed =
        setWidgetVisible(findWidget(node, "eject_models"), !hwFolded && anySharded) || changed;
    changed = setWidgetVisible(findWidget(node, "lora_mode"), !hwFolded && anySharded) || changed;

    if (changed) {
        refitNodeHeight(node, app);
    }
}

function refreshNodeDisclosure(node, app) {
    if (getNodeClass(node) === PIPELINE_NODE_TYPE) {
        updatePipelineLoaderVisibility(node, app);
    } else if (findWidget(node, "offload_mode")) {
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
    // Prefer an explicit MultiGPUDevicePlan if present, otherwise an active UNETLoaderPipelineMultiGPU.
    for (const preferredType of [PLAN_NODE_TYPE, PIPELINE_NODE_TYPE]) {
        for (const candidate of nodes) {
            if (getNodeClass(candidate) !== preferredType) continue;
            if (candidate.mode === 2 || candidate.mode === 4) continue;
            const autoWidget = findWidget(candidate, "auto_sync_canvas");
            if (!autoWidget || autoWidget.value !== false) {
                return candidate;
            }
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
    if (!widget || widget.type === "mgpu_section" || widget._mgpuCallbackHooked) return;
    const prevCallback = widget.callback;
    widget.callback = function (...args) {
        const res = prevCallback?.apply(this, args);
        onAfterChange(widget);
        return res;
    };
    widget._mgpuCallbackHooked = true;
}

function attachPlanSourceBehavior(planNode, app) {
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
        const layout = SECTION_LAYOUTS[getNodeClass(planNode)] || [];
        const foldableIds = layout
            .filter((s) => Array.isArray(s.foldWidgets) && s.foldWidgets.length > 0)
            .map((s) => s.id);
        const allFolded =
            foldableIds.length > 0 && foldableIds.every((id) => isSectionFolded(planNode, id));
        options.push(
            null,
            {
                content: allFolded
                    ? "MultiGPU: Expand All Hardware Sections"
                    : "MultiGPU: Fold All Hardware Sections",
                callback: () => {
                    planNode.properties = planNode.properties || {};
                    const next = {};
                    for (const id of foldableIds) next[id] = !allFolded;
                    planNode.properties.mgpu_folded_sections = next;
                    refreshNodeDisclosure(planNode, app);
                    app?.graph?.setDirtyCanvas?.(true, true);
                },
            },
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
    if (!isPlanSourceNode(node) && !classifyMultiGPUNode(node)) {
        return;
    }
    installSectionHeaders(node, app);

    const prevConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const res = prevConfigure?.apply(this, args);
        refreshNodeDisclosure(node, app);
        return res;
    };
    refreshNodeDisclosure(node, app);

    if (isPlanSourceNode(node)) {
        attachPlanSourceBehavior(node, app);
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
