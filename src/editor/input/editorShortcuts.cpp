#include "editor/input/editorShortcuts.h"
#include <algorithm>
#include <imgui_internal.h>
#include <stdexcept>

namespace editor {
namespace {
using A = EditorAction;
using S = ShortcutScope;
using I = Interaction;
using C = EditorContext;
using Key = ImGuiKeyChord;
constexpr int ctrl = ImGuiMod_Ctrl, shift = ImGuiMod_Shift;
bool selection(const C& c) { return c.hasSelection && !c.busy; }
bool canChooseBrush(const C& c) { return !c.busy; }
bool ready(const C& c) { return c.brushReady && !c.busy; }
bool isStroke(A a) { return a == A::Stroke || a == A::Invert || a == A::TemporarySmooth; }
}

EditorShortcuts::EditorShortcuts() {
    auto add = [this](A action, const std::string& id, const std::string& name, const char* category,
                      S scope, std::vector<Key> bindings, I kind = I::Press,
                      bool (*allowed)(const C&) = nullptr, const char* tool = "") {
        if (!allowed) allowed = scope == S::Sculpt ? ready : +[](const C& c) { return !c.busy; };
        Command cmd{id, name, category, scope, kind, bindings, bindings, allowed,
                    [this, action](float amount) { emit(action, amount); }, tool, action, {}};
        if (!registerCommand(std::move(cmd))) throw std::logic_error("Invalid editor command: " + id);
    };
    add(A::NewScene, "File.New", "New scene", "File", S::Global, {ctrl | ImGuiKey_N});
    add(A::OpenScene, "File.Open", "Open scene", "File", S::Global, {ctrl | ImGuiKey_O});
    add(A::SaveScene, "File.Save", "Save scene", "File", S::Global, {ctrl | ImGuiKey_S});
    add(A::SaveSceneAs, "File.SaveAs", "Save scene as", "File", S::Global, {ctrl | shift | ImGuiKey_S});
    add(A::Undo, "Editor.Undo", "Undo", "Edit", S::Global, {ctrl | ImGuiKey_Z}, I::Press,
        [](const C& c) { return !c.busy && (c.sculpt || c.canUndo); });
    add(A::Redo, "Editor.Redo", "Redo", "Edit", S::Global, {ctrl | shift | ImGuiKey_Z, ctrl | ImGuiKey_Y}, I::Press,
        [](const C& c) { return !c.busy && (c.sculpt || c.canRedo); });
    add(A::DuplicateSelection, "Editor.Duplicate", "Duplicate selection", "Edit", S::Global, {ctrl | ImGuiKey_D}, I::Press, selection);
    add(A::DeleteSelection, "Editor.Delete", "Delete selection", "Edit", S::Global, {ImGuiKey_Delete}, I::Press, selection);
    add(A::Rename, "Editor.Rename", "Rename selection", "Edit", S::Outliner, {ImGuiKey_F2}, I::Press, selection);
    add(A::FocusSelection, "Editor.FocusSelection", "Frame selection", "Viewport", S::Scene, {ImGuiKey_F}, I::Press, selection);
    add(A::ClearSelection, "Editor.ClearSelection", "Clear selection", "Edit", S::Scene, {ctrl | shift | ImGuiKey_A}, I::Press, selection);
    add(A::SelectMode, "Mode.Selection", "Selection", "Modes", S::Global, {ImGuiKey_S,ImGuiKey_Escape});
#ifdef VOXEL_DX12_ONLY
    add(A::Placer, "Mode.Placer", "Placer", "Modes", S::Global, {shift | ImGuiKey_P});
    add(A::Place, "Placer.Place", "Place asset", "Placer", S::Tool, {ImGuiKey_MouseLeft}, I::Temporary, nullptr, "Placer");
    add(A::PlacerLarger, "Placer.Larger", "Increase radius", "Placer", S::Tool, {ImGuiKey_RightBracket}, I::Repeat, nullptr, "Placer");
    add(A::PlacerSmaller, "Placer.Smaller", "Decrease radius", "Placer", S::Tool, {ImGuiKey_LeftBracket}, I::Repeat, nullptr, "Placer");
    add(A::PlacerWheel, "Placer.Wheel", "Step radius", "Placer", S::Tool, {ctrl | ImGuiKey_MouseWheelY}, I::Press, nullptr, "Placer");
#endif
    add(A::TemporarySelection, "Mode.HoldSelection", "Hold for selection", "Modes", S::Global, {}, I::Temporary);
    add(A::TogglePlay, "Editor.TogglePlay", "Play or stop", "Simulation", S::Global, {ctrl | ImGuiKey_P}, I::Toggle,
        [](const C& c) { return c.canPlay && !c.busy; });
    add(A::Settings, "Editor.Settings", "Keyboard shortcuts", "Edit", S::Global, {ctrl | ImGuiKey_Comma});
    add(A::ToggleTerrainContact, "Physics.TerrainContact", "Terrain capsule", "Simulation",
        S::Global, {ImGuiKey_F6}, I::Toggle);
    add(A::ToggleCameraLight, "Viewport.CameraLight", "Toggle camera light", "Viewport",
        S::Viewport, {ImGuiKey_L}, I::Toggle);
    add(A::Fullscreen, "Editor.Fullscreen", "Toggle fullscreen", "Viewport", S::Global,
        {ImGuiKey_F11, ImGuiMod_Alt | ImGuiKey_Enter}, I::Toggle);
    auto gizmo = +[](const C& c) { return !c.picking && !c.busy; };
    add(A::GizmoTranslate, "Transform.Translate", "Move", "Modes", S::Global, {ImGuiKey_W});
    add(A::GizmoRotate, "Transform.Rotate", "Rotate", "Modes", S::Global, {ImGuiKey_E});
    add(A::GizmoScale, "Transform.Scale", "Scale", "Modes", S::Global, {ImGuiKey_R});
    add(A::ToggleGizmoSpace, "Transform.ToggleSpace", "Local or world axes", "Transform", S::Viewport, {ImGuiKey_X}, I::Toggle, gizmo);
    add(A::ToggleSnap, "Transform.ToggleSnap", "Toggle snap", "Transform", S::Viewport, {ImGuiKey_V}, I::Toggle, gizmo);

    auto modeling = +[](const C& c) { return c.hovered && c.tool!="Placer" && !c.sculpt && !c.picking && !c.busy; };
    add(A::SelectObject, "Model.Select", "Select visible surface", "Modeling", S::Viewport,
        {ImGuiKey_MouseLeft}, I::Press, modeling);
    add(A::ToggleObject, "Model.Toggle", "Add or remove from selection", "Modeling", S::Viewport,
        {ctrl | ImGuiKey_MouseLeft}, I::Press, modeling);
    add(A::CycleObject, "Model.Cycle", "Cycle overlapping primitives", "Modeling", S::Viewport,
        {shift | ImGuiKey_MouseLeft}, I::Press, modeling);

    add(A::SplineEdit, "Spline.Edit", "Draw or edit spline", "Splines", S::Viewport,
        {ImGuiKey_K}, I::Toggle, gizmo);
    auto spline = [&](A action, const char* id, const char* title, std::vector<Key> bindings) {
        add(action, std::string("Spline.") + id, title, "Splines", S::Tool, bindings, I::Press,
            [](const C& c) { return !c.busy && !c.sculpt && !c.picking; }, "Spline");
    };
    spline(A::SplinePoint, "Point", "Place point or drag handle", {ImGuiKey_MouseLeft});
    spline(A::SplineTogglePoint, "TogglePoint", "Toggle point selection", {ctrl | ImGuiKey_MouseLeft});
    spline(A::SplineInsert, "Insert", "Split span or reposition selection", {shift | ImGuiKey_MouseLeft});
    spline(A::SplineDelete, "Delete", "Delete selected points", {ImGuiKey_Delete});
    spline(A::SplineClose, "Close", "Close or open path", {ImGuiKey_C});
    spline(A::SplineReverse, "Reverse", "Reverse direction", {shift | ImGuiKey_R});
    spline(A::SplineSurface, "Surface", "Snap placement to surface", {shift | ImGuiKey_S});
    spline(A::SplineFinish, "Finish", "Finish editing points", {ImGuiKey_Enter, ImGuiKey_Escape});

    auto cursor = [&](A a, const char* direction, Key key) {
        add(a, std::string("Picker.") + direction, std::string("Move cursor ") + direction,
            "Picker", S::Tool, {key}, I::Repeat, nullptr, "Picker");
    };
    cursor(A::CursorLeft, "Left", ImGuiKey_LeftArrow);
    cursor(A::CursorRight, "Right", ImGuiKey_RightArrow);
    cursor(A::CursorUp, "Up", ImGuiKey_PageUp);
    cursor(A::CursorDown, "Down", ImGuiKey_PageDown);
    cursor(A::CursorForward, "Forward", ImGuiKey_UpArrow);
    cursor(A::CursorBack, "Back", ImGuiKey_DownArrow);

    add(A::Pick, "Picker.Sample", "Pick surface", "Picker", S::Tool, {ImGuiKey_MouseLeft}, I::Press,
        [](const C& c) { return c.hovered && !c.busy; }, "Picker");

    add(A::Activate, "Sculpt.Activate", "Toggle sculpt", "Modes", S::Global, {ImGuiKey_B}, I::Press,
        [](const C& c) { return c.sculptAvailable && !c.busy; });
#ifdef VOXEL_DX12_ONLY
    add(A::ActivatePaint, "Paint.Activate", "Toggle paint", "Modes", S::Global, {ImGuiKey_P}, I::Toggle,
        [](const C& c) { return c.sculptAvailable && !c.busy; });
#endif
    for (int i = 0; i < 8; ++i) {
        const auto n = std::to_string(i + 1);
        add(A(int(A::SelectBrush1) + i), "Sculpt.SelectBrush." + n, "Select brush " + n,
            "Sculpt", S::Sculpt, {ImGuiKey_1 + i}, I::Press, canChooseBrush);
    }
    add(A::SelectBrush9, "Sculpt.ClayBuild", "Clay Build (Voxel)", "Sculpt", S::Sculpt, {ImGuiKey_9}, I::Press, canChooseBrush);
    add(A::PreviousBrush, "Sculpt.PreviousBrush", "Previous brush", "Sculpt", S::Sculpt, {ImGuiKey_Comma});
    add(A::NextBrush, "Sculpt.NextBrush", "Next brush", "Sculpt", S::Sculpt, {ImGuiKey_Period});
    add(A::AdjustRadius, "Sculpt.AdjustRadius", "Adjust radius", "Sculpt", S::Sculpt, {ImGuiKey_F}, I::Modal);
    add(A::AdjustStrength, "Sculpt.AdjustStrength", "Adjust strength", "Sculpt", S::Sculpt, {shift | ImGuiKey_F}, I::Modal);
    add(A::AdjustHardness, "Sculpt.AdjustHardness", "Adjust hardness", "Sculpt", S::Sculpt, {ctrl | ImGuiKey_F}, I::Modal);
    add(A::DecreaseRadius, "Sculpt.DecreaseRadius", "Decrease radius", "Sculpt", S::Sculpt, {ImGuiKey_LeftBracket}, I::Repeat);
    add(A::IncreaseRadius, "Sculpt.IncreaseRadius", "Increase radius", "Sculpt", S::Sculpt, {ImGuiKey_RightBracket}, I::Repeat);
    add(A::DecreaseStrength, "Sculpt.DecreaseStrength", "Decrease strength", "Sculpt", S::Sculpt, {shift | ImGuiKey_LeftBracket}, I::Repeat);
    add(A::IncreaseStrength, "Sculpt.IncreaseStrength", "Increase strength", "Sculpt", S::Sculpt, {shift | ImGuiKey_RightBracket}, I::Repeat);
    add(A::WheelRadius, "Sculpt.WheelRadius", "Step radius", "Sculpt", S::Sculpt, {ctrl | ImGuiKey_MouseWheelY});
    add(A::WheelStrength, "Sculpt.WheelStrength", "Step strength", "Sculpt", S::Sculpt, {shift | ImGuiKey_MouseWheelY});
    add(A::Stroke, "Sculpt.Stroke", "Apply brush", "Sculpt", S::Sculpt, {ImGuiKey_MouseLeft}, I::Continuous);
    add(A::Invert, "Sculpt.Invert", "Invert brush", "Sculpt", S::Sculpt, {ctrl | ImGuiKey_MouseLeft, ImGuiMod_Alt | ImGuiKey_MouseLeft}, I::Temporary);
    add(A::TemporarySmooth, "Sculpt.TemporarySmooth", "Temporary smooth", "Sculpt", S::Sculpt, {shift | ImGuiKey_MouseLeft}, I::Temporary);
    add(A::ToggleRepresentation, "Sculpt.ToggleRepresentation", "Heightfield or voxel", "Sculpt", S::Sculpt, {ImGuiKey_Tab}, I::Toggle, canChooseBrush);
    add(A::ToggleNormalLock, "Sculpt.ToggleNormalLock", "Lock normal", "Sculpt", S::Sculpt, {ImGuiKey_N}, I::Toggle);
    add(A::CycleNormalMode, "Sculpt.CycleNormalMode", "Cycle normal mode", "Sculpt", S::Sculpt, {shift | ImGuiKey_N});
    auto always = +[](const C&) { return true; };
    add(A::Cancel, "Sculpt.Cancel", "Cancel operation", "Sculpt", S::Sculpt, {ImGuiKey_Escape}, I::Press, always);
    add(A::ConfirmModal, "Modal.Confirm", "Confirm adjustment", "Modal", S::Modal, {ImGuiKey_MouseLeft, ImGuiKey_Enter}, I::Press, always);
    add(A::CancelModal, "Modal.Cancel", "Cancel adjustment", "Modal", S::Modal, {ImGuiKey_MouseRight, ImGuiKey_Escape}, I::Press, always);
    refreshLabels();
}

const Command* CommandRegistry::find(const std::string& id) const {
    for (const auto& cmd : commands) if (cmd.id == id) return &cmd;
    return nullptr;
}

bool CommandRegistry::registerCommand(Command cmd) {
    if (cmd.id.empty() || cmd.name.empty() || cmd.category.empty() || !cmd.available || !cmd.execute ||
        (cmd.scope == S::Tool && cmd.tool.empty())) return false;
    if (find(cmd.id) || size_t(cmd.action) >= size_t(A::Count)) return false;
    for (const auto& other : commands) {
        if (cmd.action != A::None && cmd.action == other.action) return false;
        if (!overlaps(cmd, other)) continue;
        for (auto chord : cmd.defaults)
            if (std::find(other.bindings.begin(), other.bindings.end(), chord) != other.bindings.end()) return false;
    }
    for (auto chord : cmd.defaults)
        if (!canBind(cmd, chord) || std::count(cmd.defaults.begin(), cmd.defaults.end(), chord) != 1) return false;
    cmd.bindings = cmd.defaults;
    for (auto chord : cmd.bindings) {
        if (!cmd.display.empty()) cmd.display += " / ";
        cmd.display += label(chord);
    }
    commands.push_back(std::move(cmd));
    return true;
}

int ContextResolver::rank(const Command& cmd, const C& c, bool modal) {
    if (c.captured || c.focusLost) return -1;
    if (modal) return cmd.scope == S::Modal ? 6 : -1;
    if (c.navigating || (!c.editing && cmd.action != A::TogglePlay && cmd.action != A::Fullscreen)) return -1;
    switch (cmd.scope) {
    case S::Global: return 0;
    case S::Scene: return c.outliner || c.viewport ? 1 : -1;
    case S::Outliner: return c.outliner ? 2 : -1;
    case S::Viewport: return c.viewport ? 3 : -1;
    case S::Sculpt: return c.viewport && c.sculpt ? 4 : -1;
    case S::Tool: return c.viewport && c.tool == cmd.tool ? 5 : -1;
    default: return -1;
    }
}

const Command* EditorShortcuts::resolve(Key chord, const C& c) const {
    const auto key = ImGuiKey(chord & ~ImGuiMod_Mask_);
    // Mouse bindings apply to the image, never to clicks on UI widgets.
    if (key >= ImGuiKey_MouseLeft && (!c.hovered || !c.viewport)) return nullptr;
    if (modalActive()) chord = key; // Fine adjustment and initiating modifiers may still be down.
    const Command* best = nullptr;
    int priority = -1;
    for (auto& cmd : commands) {
        const int rank = ContextResolver::rank(cmd, c, modalActive());
        if (rank <= priority || std::find(cmd.bindings.begin(), cmd.bindings.end(), chord) == cmd.bindings.end()) continue;
        best = &cmd;
        priority = rank;
    }
    // A disabled specific command still owns its gesture. Never fall through to a destructive edit.
    return best && best->available(c) ? best : nullptr;
}

bool EditorShortcuts::invoke(A action, const C& context) {
    for (auto& cmd : commands) {
        if (action == A::None || cmd.action != action || ContextResolver::rank(cmd, context, modalActive()) < 0 || !cmd.available(context)) continue;
        cmd.execute(1);
        return true;
    }
    return false;
}

C EditorShortcuts::poll(C context) {
    auto input = EditorInputManager::sample(context, strokeDown());
    dispatch(input, context);
    // ImGui processes tab navigation before widgets are drawn. Reserve the
    // next event only while a viewport binding actually owns Tab.
    if (context.viewport && !context.captured && !context.focusLost && (modalActive() || resolve(ImGuiKey_Tab, context)))
        ImGui::SetKeyOwner(ImGuiKey_Tab, ImGui::GetID("##ViewportShortcuts"));
    return context;
}

void EditorShortcuts::dispatch(const InputFrame& frame, const C& c) {
    // Give the physical press an identity before any command can reject it.
    // ImGui's ordered event queue separates a down/up pair across frames.
    if (!frame.pressed.empty()) ++lastPress;
    if (finishing) abortModal();
    triggered.fill(false);
    heldActions.fill(false);
    values.fill(0);
    movement = 0;
    usedWheel = false;
    blockCamera = c.captured || c.focusLost || modalActive();
    const bool lost = !c.viewport || !c.sculpt || !c.editing ||
                      c.focusLost || c.captured || !c.brushReady;
    if (modalActive()) {
        const auto& owner = commands[modalIndex];
        auto context = c;
        context.navigating = false; // RMB belongs to the modal until completion.
        if (!c.viewport || !c.hovered || ContextResolver::rank(owner, context, false) < 0 ||
            !owner.available(context)) emit(A::CancelModal, 1);
        else {
            movement = frame.movement * ((frame.modifiers & shift) ? .1f : 1.f);
            if (owner.move && movement != 0) owner.move(movement);
            for (auto chord : frame.pressed) {
                if (auto* cmd = resolve(chord, c)) {
                    cmd->execute(1);
                    break;
                }
            }
        }
        return;
    }
    if (strokeDown()) {
        // The image retains its drag while the pointer is outside or the
        // camera moves. The panel suspends sampling until it can aim again.
        blockCamera = true;
        if (lost) emit(A::Cancel, 1);
        else if (!frame.held(strokeKey)) strokeKey = ImGuiKey_None;
        else {
            // Only step-radius commands may change the live brush. Keep
            // modal tools, history and the stroke's physical owner isolated.
            const auto radiusStep=[&](Key chord,bool repeat) {
                auto context=c;
                context.busy=false;
                const auto* cmd=resolve(chord,context);
                if(!cmd || (repeat && cmd->interaction!=I::Repeat)) return;
                if(cmd->action!=A::IncreaseRadius && cmd->action!=A::DecreaseRadius &&
                   cmd->action!=A::WheelRadius) return;
                const bool wheel=(chord & ~ImGuiMod_Mask_)==ImGuiKey_MouseWheelY;
                usedWheel|=wheel;
                cmd->execute(wheel ? frame.wheel : 1.f);
            };
            for(auto chord:frame.pressed) radiusStep(chord,false);
            for(auto chord:frame.repeated) radiusStep(chord,true);
            // Re-evaluate the override on the original physical key. Changing
            // modifiers during a drag never starts another stroke.
            const Key current = frame.modifiers | strokeKey;
            auto match = [&](Key chord, A filter = A::None) {
                for (const auto& cmd : commands) {
                    if (!isStroke(cmd.action) || (filter != A::None && cmd.action != filter)) continue;
                    if (std::find(cmd.bindings.begin(), cmd.bindings.end(), chord) == cmd.bindings.end()) continue;
                    heldActions[size_t(cmd.action)] = true;
                    return true;
                }
                return false;
            };
            // Respect exact remappings. Otherwise Shift can temporarily
            // smooth an inverted gesture without releasing Ctrl or Alt.
            if (!match(current) && (frame.modifiers & shift))
                match(shift | strokeKey, A::TemporarySmooth);
        }
        for (auto chord : frame.pressed) {
            // Esc belongs to the stroke even with Shift held or during a pan.
            auto context = c;
            context.navigating = false;
            auto* cmd = resolve(chord, context);
            if (!cmd || cmd->action != A::Cancel) cmd = resolve(chord & ~ImGuiMod_Mask_, context);
            if (cmd && cmd->action == A::Cancel) cmd->execute(1);
        }
        return;
    }
    held.erase(std::remove_if(held.begin(), held.end(), [&](const Held& h) {
        const auto& cmd = commands[h.index];
        if (resolve(h.chord, c) != &cmd) {
            if (cmd.finish) cmd.finish(false);
            return true;
        }
        if (!frame.held(ImGuiKey(h.chord & ~ImGuiMod_Mask_))) {
            if (cmd.interaction == I::Release) cmd.execute(1);
            if (cmd.finish) cmd.finish(true);
            return true;
        }
        if ((h.chord & ImGuiMod_Mask_) != frame.modifiers) {
            if (cmd.finish) cmd.finish(false);
            return true;
        }
        heldActions[size_t(cmd.action)] = true;
        if (cmd.interaction == I::Continuous) cmd.execute(1);
        return false;
    }), held.end());
    for (auto chord : frame.repeated)
        if (auto* cmd = resolve(chord, c); cmd && cmd->interaction == I::Repeat) cmd->execute(1);

    for (auto chord : frame.pressed) {
        const auto key = ImGuiKey(chord & ~ImGuiMod_Mask_);
        const auto* cmd = resolve(chord, c);
        // ImGui transfers focus to a clicked image at EndFrame. Permit
        // this mouse press alone to acquire a sculpt gesture. Keyboard
        // shortcuts, widgets and other commands keep their normal focus.
        if (!cmd && !c.viewport && c.sculpt && c.hovered && key == ImGuiKey_MouseLeft) {
            auto focused = c;
            focused.viewport = true;
            cmd = resolve(chord, focused);
            if (cmd && !isStroke(cmd->action)) continue;
        }
        if (!cmd && !c.viewport && (c.tool == "Spline" || c.tool == "Placer") && c.hovered && key == ImGuiKey_MouseLeft) {
            auto focused = c;
            focused.viewport = true;
            cmd = resolve(chord, focused);
            if (cmd && cmd->tool != c.tool) continue;
        }
        if (!cmd) continue;
        const bool wheel = key == ImGuiKey_MouseWheelY;
        usedWheel |= wheel;
        if (isStroke(cmd->action) || cmd->interaction == I::Modal) {
            if (!c.hovered) continue;
            endHeld();
            if (isStroke(cmd->action)) {
                blockCamera = true;
                strokeKey = key;
                heldActions[size_t(cmd->action)] = true;
            } else {
                modalIndex = size_t(cmd - commands.data());
                blockCamera = true;
            }
            cmd->execute(1);
            break;
        }
        if (cmd->interaction == I::Continuous || cmd->interaction == I::Temporary || cmd->interaction == I::Release) {
            held.push_back({size_t(cmd - commands.data()), chord});
            if (cmd->interaction == I::Release) continue;
            heldActions[size_t(cmd->action)] = true;
        }
        cmd->execute(wheel ? frame.wheel : 1.f);
        if(cmd->category=="Modes") break;
    }
}

void EditorShortcuts::emit(A action, float amount) {
    triggered[size_t(action)] = true;
    values[size_t(action)] = amount;
    if (action == A::Cancel) {
        strokeKey = ImGuiKey_None;
        for (auto handle : {A::Stroke, A::Invert, A::TemporarySmooth}) heldActions[size_t(handle)] = false;
    }
    if (modalActive() && (action == A::CancelModal || action == A::ConfirmModal)) {
        const auto& owner = commands[modalIndex];
        finishing = true;
        if (owner.finish) owner.finish(action == A::ConfirmModal);
    }
}
void EditorShortcuts::abortModal() {
    if (modalActive() && !finishing && commands[modalIndex].finish) commands[modalIndex].finish(false);
    modalIndex = size_t(-1);
    finishing = false;
    movement = 0;
}
void EditorShortcuts::endHeld() {
    for (const auto& h : held) {
        const auto& cmd = commands[h.index];
        if (cmd.finish) cmd.finish(false);
    }
    held.clear();
}
void EditorShortcuts::clear() {
    triggered.fill(false);
    values.fill(0);
    heldActions.fill(false);
    usedWheel = blockCamera = false;
    endHeld();
    strokeKey = ImGuiKey_None;
    abortModal();
}
bool EditorShortcuts::consume(A a) {
    if (!isTriggered(a)) return false;
    triggered[size_t(a)] = false;
    return true;
}
bool EditorShortcuts::isTriggered(A a) const {
    return size_t(a) < count && triggered[size_t(a)];
}
const char* EditorShortcuts::labelFor(A a) const {
    for (auto& cmd : commands) if (cmd.action == a) return cmd.display.c_str();
    return "";
}
}
