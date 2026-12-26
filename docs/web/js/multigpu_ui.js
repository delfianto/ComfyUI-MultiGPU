/**
 * Non-destructive progressive disclosure for ComfyUI-MultiGPU sharding controls.
 *
 * Keeps unified MultiGPU loaders compact on the canvas when offload_mode is "auto",
 * while preserving every widget in node.widgets so graphToPrompt() and saved
 * workflows remain 100% deterministic.
 */

function resolveComfyApp() {
    if (typeof window !== "undefined" && window.comfyAPI?.app?.app) {
        return Promise.resolve(window.comfyAPI.app.app);
    }
    return import("../../scripts/app.js").then((mod) => mod.app);
}

function findWidget(node, name) {
    return node.widgets?.find((w) => w.name === name) ?? null;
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

function updateAdvancedCheckpointVisibility(node, app) {
    const unetModeWidget = findWidget(node, "unet_offload_mode");
    const clipModeWidget = findWidget(node, "clip_offload_mode");
    if (!unetModeWidget && !clipModeWidget) return;

    const uMode = unetModeWidget?.value || "auto";
    const cMode = clipModeWidget?.value || "auto";
    const anySharded = uMode !== "auto" || cMode !== "auto";

    let changed = false;
    changed =
        setWidgetVisible(findWidget(node, "unet_virtual_vram_gb"), uMode === "virtual_vram") ||
        changed;
    changed =
        setWidgetVisible(findWidget(node, "unet_donor_device"), uMode === "virtual_vram") ||
        changed;
    changed =
        setWidgetVisible(findWidget(node, "unet_expert_mode_allocations"), uMode === "expert") ||
        changed;

    changed =
        setWidgetVisible(findWidget(node, "clip_virtual_vram_gb"), cMode === "virtual_vram") ||
        changed;
    changed =
        setWidgetVisible(findWidget(node, "clip_donor_device"), cMode === "virtual_vram") ||
        changed;
    changed =
        setWidgetVisible(findWidget(node, "clip_expert_mode_allocations"), cMode === "expert") ||
        changed;

    changed = setWidgetVisible(findWidget(node, "high_precision_loras"), anySharded) || changed;
    changed = setWidgetVisible(findWidget(node, "eject_models"), anySharded) || changed;
    changed = setWidgetVisible(findWidget(node, "lora_mode"), anySharded) || changed;

    if (changed) {
        refitNodeHeight(node, app);
    }
}

function hookModeWidget(widget, refresh) {
    if (!widget || widget._mgpuHooked) return;
    const prevCallback = widget.callback;
    widget.callback = function (...args) {
        const res = prevCallback?.apply(this, args);
        refresh();
        return res;
    };
    widget._mgpuHooked = true;
}

function attachProgressiveDisclosure(node, app) {
    const singleMode = findWidget(node, "offload_mode");
    const unetMode = findWidget(node, "unet_offload_mode");
    const clipMode = findWidget(node, "clip_offload_mode");
    if (!singleMode && !unetMode && !clipMode) return;

    const refresh = singleMode
        ? () => updateSingleComponentVisibility(node, app)
        : () => updateAdvancedCheckpointVisibility(node, app);

    hookModeWidget(singleMode, refresh);
    hookModeWidget(unetMode, refresh);
    hookModeWidget(clipMode, refresh);

    const prevConfigure = node.onConfigure;
    node.onConfigure = function (...args) {
        const res = prevConfigure?.apply(this, args);
        refresh();
        return res;
    };

    refresh();
}

resolveComfyApp().then((app) => {
    if (!app?.registerExtension) return;
    app.registerExtension({
        name: "ComfyUI.MultiGPU.ProgressiveUI",
        nodeCreated(node) {
            attachProgressiveDisclosure(node, app);
        },
    });
});
