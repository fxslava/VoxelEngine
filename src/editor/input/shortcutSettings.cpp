#include "editor/input/editorShortcuts.h"

#include <windows.h>
#include <commdlg.h>

#include <algorithm>
#include <cctype>
#include <set>

namespace editor {
namespace {
constexpr ImVec4 warning{1.0f, .65f, .32f, 1.0f};
constexpr int resetRow = -2;

std::filesystem::path chooseProfile(bool exporting, DWORD& error) {
    std::wstring name = exporting ? L"ISOLITH-keymap.json" : L"";
    name.resize(32768);
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = GetActiveWindow();
    dialog.lpstrTitle = exporting ? L"Export Keyboard Shortcuts" : L"Import Keyboard Shortcuts";
    dialog.lpstrFilter = L"Keymap (*.json)\0*.json\0";
    dialog.lpstrDefExt = L"json";
    dialog.lpstrFile = name.data();
    dialog.nMaxFile = static_cast<DWORD>(name.size());
    dialog.Flags = OFN_PATHMUSTEXIST | OFN_EXPLORER | OFN_NOCHANGEDIR |
                   (exporting ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
    if (exporting ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog))
        return std::filesystem::path(name.c_str());
    error = CommDlgExtendedError();
    return {};
}

std::string normalized(const std::string& value) {
    std::string result;
    for (unsigned char c : value)
        if (!std::isspace(c)) result += static_cast<char>(std::tolower(c));
    return result;
}

bool requiresBinding(const Command& cmd) {
    return cmd.action == EditorAction::CancelModal || cmd.action == EditorAction::ConfirmModal;
}

void closeCapture(std::string& id) {
    id.clear();
    ImGui::CloseCurrentPopup();
}
}

bool EditorShortcuts::drawSettings(bool& open, const std::filesystem::path& profile,
                                   const std::function<void()>& graphics) {
    if (!open) return false;
    const float em = ImGui::GetFontSize();
    const ImVec2 area = ImGui::GetMainViewport()->WorkSize;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_FirstUseEver, {.5f, .5f});
    ImGui::SetNextWindowSize({std::min(area.x, 62 * em), std::min(area.y, 41 * em)}, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Editor Settings", &open)) {
        ImGui::End();
        return false;
    }

    bool suppress = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    auto& ui = settings;
    auto persist = [&] {
        clear();
        refreshLabels();
        saveProfile(profile);
        suppress = true;
    };
    auto transfer = [&](bool exporting) {
        suppress = true;
        DWORD error = 0;
        const auto path = chooseProfile(exporting, error);
        if (error) {
            profileError = true;
            profileStatus = "Cannot open the keymap dialog. Windows error " + std::to_string(error);
        } else if (!path.empty()) {
            if (exporting) {
                saveProfile(path);
            } else if (loadProfile(path)) {
                const auto message = profileStatus;
                if (saveProfile(profile)) profileStatus = message;
            }
        }
    };

    if (graphics) graphics();
    ImGui::SeparatorText("Keyboard Shortcuts");
    if (ImGui::Button("Import...")) transfer(false);
    ImGui::SetItemTooltip("Replace the current keymap with a JSON profile.");
    ImGui::SameLine();
    if (ImGui::Button("Export...")) transfer(true);
    ImGui::SetItemTooltip("Save a copy of the active keymap as JSON.");
    ImGui::SameLine();
    if (ImGui::Button("Restore defaults...")) ImGui::OpenPopup("Restore all shortcuts?");
    if (ImGui::BeginPopupModal("Restore all shortcuts?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        suppress = true;
        ImGui::TextUnformatted("Replace all custom shortcuts for both editors?");
        if (ImGui::Button("Restore defaults")) {
            for (auto& cmd : commands) cmd.bindings = cmd.defaults;
            persist();
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    ImGui::TextDisabled("More specific shortcuts take priority. For example, Sculpt overrides Scene in the viewport.");
    const float width = ImGui::GetContentRegionAvail().x;
    const float filterWidth = std::min(16 * em, width * .36f);
    ImGui::SetNextItemWidth(std::max(em, width - filterWidth - ImGui::GetStyle().ItemSpacing.x));
    ImGui::InputTextWithHint("##search", "Search commands or shortcuts", ui.search, sizeof(ui.search));
    ImGui::SameLine();
    ImGui::SetNextItemWidth(filterWidth);
    if (ImGui::BeginCombo("##category", ui.category.empty() ? "All categories" : ui.category.c_str())) {
        if (ImGui::Selectable("All categories", ui.category.empty())) ui.category.clear();
        std::set<std::string> categories;
        for (const auto& cmd : commands) categories.insert(cmd.category);
        for (const auto& category : categories)
            if (ImGui::Selectable(category.c_str(), ui.category == category)) ui.category = category;
        ImGui::EndCombo();
    }

    const auto query = normalized(ui.search);
    auto matches = [&](const Command& cmd) {
        if (!ui.category.empty() && ui.category != cmd.category) return false;
        if (query.empty() || normalized(cmd.name).find(query) != std::string::npos ||
            normalized(cmd.id).find(query) != std::string::npos ||
            normalized(scopeName(cmd.scope)).find(query) != std::string::npos) return true;
        for (auto chord : cmd.bindings)
            if (normalized(label(chord)).find(query) != std::string::npos) return true;
        return false;
    };
    bool requested = false;
    auto edit = [&](const Command& cmd, int index) {
        ui.capturing = cmd.id;
        ui.index = index;
        ui.pending = 0;
        requested = true;
    };

    // One row per command, even when it has no bindings. Keep the table
    // scrollable in both directions for narrow docked settings windows.
    const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH |
                       ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX | ImGuiTableFlags_Resizable;
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, {6, 5});
    if (ImGui::BeginTable("##commands", 4, flags, {0, -ImGui::GetFrameHeightWithSpacing()},
                          std::max(width - ImGui::GetStyle().ScrollbarSize, 48 * em))) {
        ImGui::TableSetupColumn("Command", ImGuiTableColumnFlags_WidthStretch, 1.1f);
        ImGui::TableSetupColumn("Context", ImGuiTableColumnFlags_WidthFixed, 7 * em);
        ImGui::TableSetupColumn("Shortcut", ImGuiTableColumnFlags_WidthStretch, 1.2f);
        ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 9 * em);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        size_t rows = 0;
        for (auto& cmd : commands) {
            if (!matches(cmd)) continue;
            ++rows;
            ImGui::PushID(cmd.id.c_str());
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextWrapped("%s", cmd.name.c_str());
            ImGui::SetItemTooltip("%s\n%s", cmd.id.c_str(), cmd.category.c_str());
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled("%s", cmd.tool.empty() ? scopeName(cmd.scope) : cmd.tool.c_str());
            ImGui::TableNextColumn();
            if (cmd.bindings.empty()) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextDisabled("Unassigned");
            }
            for (size_t j = 0; j < cmd.bindings.size(); ++j) {
                ImGui::PushID(static_cast<int>(j));
                if (ImGui::Button(label(cmd.bindings[j]).c_str())) edit(cmd, static_cast<int>(j));
                ImGui::SetItemTooltip("Change this shortcut");
                ImGui::SameLine();
                const bool lastRequired = requiresBinding(cmd) && cmd.bindings.size() == 1;
                ImGui::BeginDisabled(lastRequired);
                const bool remove = ImGui::Button("x");
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                    ImGui::SetTooltip("%s", lastRequired ? "Keep one shortcut for this modal command."
                                                         : "Remove this shortcut");
                ImGui::PopID();
                if (remove) {
                    cmd.bindings.erase(cmd.bindings.begin() + j);
                    persist();
                    break;
                }
            }
            ImGui::TableNextColumn();
            if (ImGui::Button("+ Add")) edit(cmd, -1);
            ImGui::SameLine();
            ImGui::BeginDisabled(cmd.defaults == cmd.bindings);
            if (ImGui::Button("Reset")) edit(cmd, resetRow);
            ImGui::EndDisabled();
            ImGui::PopID();
        }
        if (!rows) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextDisabled("No matching commands");
        }
        ImGui::EndTable();
    }
    ImGui::PopStyleVar();

    const auto location = profile.u8string();
    ImGui::AlignTextToFramePadding();
    if (profileError) ImGui::TextColored(warning, "%s", profileStatus.c_str());
    else ImGui::TextDisabled("%s", profileStatus.empty() ? "Changes apply immediately to this editor." : profileStatus.c_str());
    ImGui::SetItemTooltip("%s\n%s", profileStatus.c_str(), location.c_str());

    if (requested) ImGui::OpenPopup("Edit shortcut");
    if (ImGui::BeginPopupModal("Edit shortcut", nullptr,
                               ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNav)) {
        suppress = true;
        const auto it = std::find_if(commands.begin(), commands.end(),
                                     [&](const Command& c) { return c.id == ui.capturing; });
        if (it == commands.end() || ImGui::GetIO().AppFocusLost) {
            closeCapture(ui.capturing);
        } else {
            const size_t index = static_cast<size_t>(it - commands.begin());
            const bool resetting = ui.index == resetRow;
            ImGui::TextDisabled("%s   /   %s", it->category.c_str(), scopeName(it->scope));
            ImGui::SeparatorText(it->name.c_str());
            if (resetting) {
                ImGui::TextUnformatted("Restore this command's default shortcuts?");
                for (auto chord : it->defaults) ImGui::BulletText("%s", label(chord).c_str());
            } else {
                ImGui::TextUnformatted("Press a key, click in the box or scroll over it.");
                ImGui::TextDisabled("Hold modifiers as needed. Escape is also assignable.");
                const auto caption = ui.pending ? label(ui.pending) : "Waiting for input...";
                ImGui::Button(caption.c_str(), {29 * em, 3 * em});
                const bool overBox = ImGui::IsItemHovered();
                if (!ImGui::IsWindowAppearing()) {
                    for (auto chord : pressedChords()) {
                        const int key = chord & ~ImGuiMod_Mask_;
                        if (key >= ImGuiKey_MouseLeft && key <= ImGuiKey_MouseWheelY && !overBox) continue;
                        ui.pending = chord;
                        break;
                    }
                }
            }

            std::set<size_t> displaced;
            auto inspect = [&](ImGuiKeyChord chord) {
                for (auto owner : conflicts(index, chord)) displaced.insert(owner);
            };
            bool valid = resetting || ui.pending != 0;
            if (resetting) {
                for (auto chord : it->defaults) inspect(chord);
            } else if (ui.pending) {
                const auto& row = it->bindings;
                if (!canBind(*it, ui.pending)) {
                    ImGui::TextColored(warning, "This gesture is unavailable in this context.");
                    valid = false;
                } else if (std::find(row.begin(), row.end(), ui.pending) != row.end()) {
                    ImGui::TextColored(warning, "Already assigned to this command.");
                    valid = false;
                } else inspect(ui.pending);
            }
            // Different priority levels may deliberately share a shortcut.
            // Explain the shadowing so a user does not mistake it for a lost binding.
            if (valid && !resetting && it->scope != ShortcutScope::Modal) {
                for (const auto& other : commands) {
                    if (other.scope == ShortcutScope::Modal || other.scope == it->scope ||
                        std::find(other.bindings.begin(), other.bindings.end(), ui.pending) == other.bindings.end()) continue;
                    auto viewportOnly = [](ShortcutScope s) {
                        return s == ShortcutScope::Viewport || s == ShortcutScope::Sculpt || s == ShortcutScope::Tool;
                    };
                    if ((it->scope == ShortcutScope::Outliner && viewportOnly(other.scope)) ||
                        (other.scope == ShortcutScope::Outliner && viewportOnly(it->scope))) continue;
                    const auto& winner = it->scope > other.scope ? *it : other;
                    ImGui::TextDisabled("Also used by %s (%s).", other.name.c_str(), scopeName(other.scope));
                    ImGui::TextDisabled("%s takes priority in %s.", winner.name.c_str(),
                                        winner.tool.empty() ? scopeName(winner.scope) : winner.tool.c_str());
                }
            }
            if (!displaced.empty()) {
                ImGui::TextColored(warning, "Reassigning removes conflicting shortcuts from");
                for (size_t owner : displaced) {
                    const auto& other = commands[owner];
                    ImGui::BulletText("%s (%s)", other.name.c_str(), scopeName(other.scope));
                    const auto claimed = [&](ImGuiKeyChord chord) {
                        if (!resetting) return ui.pending == chord;
                        return std::find(it->defaults.begin(), it->defaults.end(), chord) != it->defaults.end();
                    };
                    if (requiresBinding(other) && std::all_of(other.bindings.begin(), other.bindings.end(), claimed)) {
                        ImGui::TextColored(warning, "Add an alternative shortcut to that command first.");
                        valid = false;
                    }
                }
            }
            ImGui::Separator();
            ImGui::BeginDisabled(!valid);
            if (ImGui::Button(!displaced.empty() ? "Reassign" : resetting ? "Reset" : "Apply")) {
                if (resetting) {
                    it->bindings.clear();
                    for (auto chord : it->defaults) assign(index, chord, -1, true);
                    persist();
                } else if (assign(index, ui.pending, ui.index, true)) {
                    persist();
                } else {
                    profileError = true;
                    profileStatus = "Cannot assign this shortcut.";
                }
                closeCapture(ui.capturing);
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Cancel")) closeCapture(ui.capturing);
        }
        ImGui::EndPopup();
    }
    ImGui::End();
    return suppress;
}
}
