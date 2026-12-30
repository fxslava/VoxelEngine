#include "editor/input/editorShortcuts.h"
#include "editor/input/cameraPreference.h"
#include "editor/input/graphicsPreference.h"
#include "material/contract.h"

#include <nlohmann/json.hpp>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <set>
#include <stdexcept>

namespace editor {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr unsigned profileVersion = 1;
constexpr size_t maxBytes = 1024 * 1024;

Json readDocument(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open the keymap file.");
    const auto length = in.tellg();
    if (length <= 0 || length > std::streamoff(maxBytes))
        throw std::runtime_error("The keymap is empty or larger than 1 MiB.");
    std::string bytes(static_cast<size_t>(length), '\0');
    in.seekg(0);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("Cannot read the complete keymap.");

    // The default JSON object parser silently keeps the last duplicate key.
    // Reject ambiguous profiles instead, before mutating any live shortcuts.
    std::vector<std::set<std::string>> keys;
    return Json::parse(bytes, [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 8) throw std::runtime_error("Invalid keymap nesting.");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("Duplicate field or command in keymap.");
        return true;
    });
}

// Never truncate a known-good profile. Stage alongside it for a same-volume
// rename, including when a second editor is writing the same user profile.
void writeDocument(const fs::path& path, const std::string& bytes) {
    if (bytes.size() > maxBytes) throw std::runtime_error("The keymap exceeds 1 MiB.");
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    static std::atomic<unsigned> sequence{0};
    auto staged = path;
    staged += L".tmp-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
              std::to_wstring(GetTickCount64()) + L"-" + std::to_wstring(sequence++);
    const HANDLE file = CreateFileW(staged.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        throw std::runtime_error("Cannot create a temporary keymap in this folder.");
    DWORD written = 0;
    const bool complete = WriteFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr)
                       && written == bytes.size() && FlushFileBuffers(file);
    const bool closed = CloseHandle(file) != FALSE;
    if (!complete || !closed || !MoveFileExW(staged.c_str(), path.c_str(),
                                              MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(staged.c_str());
        throw std::runtime_error("Cannot replace the keymap. Check access and disk space.");
    }
}
}

std::filesystem::path EditorShortcuts::userProfilePath() {
    // Use the roaming Windows profile even for portable builds. Never fall
    // back to the installation directory or the most recently opened project.
    const DWORD capacity = GetEnvironmentVariableW(L"APPDATA", nullptr, 0);
    if (!capacity) return {};
    std::wstring root(capacity, L'\0');
    const DWORD length = GetEnvironmentVariableW(L"APPDATA", root.data(), capacity);
    if (!length || length >= capacity) return {};
    root.resize(length);
    if (!fs::path(root).is_absolute()) return {};
    return fs::path(root) / L"ISOLITH" / L"keymap.json";
}

fs::path graphicsProfile() {
    auto path = EditorShortcuts::userProfilePath();
    if (!path.empty()) path.replace_filename("graphics.json");
    return path;
}

static std::optional<bool> loadGraphicsFlag(const fs::path& path, const char* key) {
    try {
        if (path.empty() || !fs::exists(path)) return {};
        return readDocument(path).at(key).get<bool>();
    } catch (const std::exception&) {
        return {};
    }
}

static bool saveGraphicsFlag(const fs::path& path, const char* key, bool enabled) {
    if (path.empty()) return false;
    try {
        auto doc = fs::exists(path) ? readDocument(path) : Json::object();
        if (!doc.is_object()) return false;
        doc[key] = enabled;
        writeDocument(path, doc.dump(2) + "\n");
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::optional<bool> loadVsync(const fs::path& path) {
    return loadGraphicsFlag(path, "vsync");
}

bool saveVsync(const fs::path& path, bool enabled) {
    return saveGraphicsFlag(path, "vsync", enabled);
}

core::MotionSettings loadMotion(const fs::path& path) {
    try {
        if (path.empty() || !fs::exists(path)) return {};
        const auto j=readDocument(path).at("motionBlur");
        core::MotionSettings m;
        m.enabled=j.at("enabled").get<bool>();
        auto read=[&](const char* key,int fallback) {
            if(!j.contains(key)) return fallback;
            const auto& v=j.at(key);
            if(!v.is_number_integer() || v<0 || v>360) throw std::invalid_argument(key);
            return v.get<int>();
        };
        m.angle=read("angle",m.angle);
        m.radius=read("radius",m.radius);
        m.samples=read("samples",m.samples);
        m.fps=read("fps",m.fps);
        if (m.valid()) return m;
    } catch (const std::exception&) {}
    return {};
}

bool saveMotion(const fs::path& path,const core::MotionSettings& m) {
    if(path.empty() || !m.valid()) return false;
    try {
        auto doc=fs::exists(path) ? readDocument(path) : Json::object();
        if(!doc.is_object()) return false;
        doc["motionBlur"]={{"enabled",m.enabled},{"angle",m.angle},{"radius",m.radius},
                           {"samples",m.samples},{"fps",m.fps}};
        writeDocument(path,doc.dump(2)+"\n");
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

void LightingPreference::initialize(wave6::Settings& settings, const fs::path& path,
                                    bool interactive, std::optional<bool> startup) {
    profile = path;
    persistent = interactive;
    startupOverride = startup.has_value();
    failed = false;
    settings.editorEvaluation = startup;
    if (persistent && !startupOverride)
        settings.editorEvaluation = loadGraphicsFlag(profile, "simplifiedLighting");
}

void LightingPreference::select(wave6::Settings& settings, bool simplified) {
    settings.editorEvaluation = simplified;
    startupOverride = false;
    failed = persistent && !saveGraphicsFlag(profile, "simplifiedLighting", simplified);
}

fs::path cameraLightProfile() {
    auto path = EditorShortcuts::userProfilePath();
    if (!path.empty()) path.replace_filename("camera-light.json");
    return path;
}

CameraLightSettings loadCameraLight(const fs::path& path) {
    CameraLightSettings s;
    try {
        if (path.empty() || !fs::exists(path)) return s;
        const auto j = readDocument(path);
        if (!j.is_object()) return s;
        const auto read = [&](const char* key, float fallback, float lo, float hi) {
            const auto value = j.value(key, fallback);
            if (!std::isfinite(value)) return fallback;
            return std::clamp(value, lo, hi);
        };
        s.mode = static_cast<int>(read("mode", 0, 0, 3));
        s.intensity = read("intensity", s.intensity, 0, 10);
        s.temperature = read("temperature", s.temperature, 1500, 12000);
        s.radius = read("radius", s.radius, .5f, 200);
        s.attenuation = read("attenuation", s.attenuation, .1f, 8);
        s.outerAngle = read("outerAngle", s.outerAngle, 2, 89);
        s.innerAngle = read("innerAngle", s.innerAngle, 1, s.outerAngle - 1);
        return s;
    } catch (const std::exception&) {
        return {};
    }
}

bool saveCameraLight(const fs::path& path, const CameraLightSettings& s) {
    if (path.empty()) return false;
    try {
        const Json j = {{"mode", s.mode}, {"intensity", s.intensity}, {"temperature", s.temperature},
                        {"radius", s.radius}, {"attenuation", s.attenuation},
                        {"innerAngle", s.innerAngle}, {"outerAngle", s.outerAngle}};
        writeDocument(path, j.dump(2) + "\n");
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool loadCameraCollision(const fs::path& path) {
    try {
        if (path.empty() || !fs::exists(path)) return true;
        return readDocument(path).at("collision").get<bool>();
    } catch (const std::exception&) {
        return true;
    }
}

bool saveCameraCollision(const fs::path& path, bool enabled) {
    if (path.empty()) return false;
    try {
        writeDocument(path, Json{{"collision", enabled}}.dump() + "\n");
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool EditorShortcuts::saveProfile(const fs::path& path) {
    try {
        if (path.empty()) throw std::runtime_error("User profile folder unavailable.");
        Json bindings = Json::object();
        for (const auto& command : commands) {
            auto& row = bindings[command.id] = Json::array();
            for (auto chord : command.bindings) row.push_back(label(chord));
        }
        const Json doc = {{"version", profileVersion}, {"bindings", std::move(bindings)}};
        writeDocument(path, doc.dump(2) + "\n");
        profileStatus = path == userProfilePath() ? "Changes saved" : "Keymap exported";
        profileError = false;
        return true;
    } catch (const std::exception& e) {
        profileStatus = std::string("Keymap not saved. ") + e.what();
        profileError = true;
        return false;
    }
}

bool EditorShortcuts::loadProfile(const fs::path& path) {
    try {
        if (path.empty()) throw std::runtime_error("User profile folder unavailable.");
        const Json doc = readDocument(path);
        if (!doc.contains("version") || !doc.at("version").is_number_integer() ||
            doc.at("version") != profileVersion)
            throw std::runtime_error("Unsupported keymap version.");
        if (!doc.contains("bindings") || !doc.at("bindings").is_object())
            throw std::runtime_error("Expected a bindings object.");
        auto bindings = doc.at("bindings");
        // Version 1 saved even untouched defaults. Migrate only those exact
        // rows so unbound and customized commands survive the scope change.
        if (!bindings.contains("Paint.Activate") && bindings.contains("Spline.Edit")
            && bindings.at("Spline.Edit")==Json::array({"P"}))
            bindings.erase("Spline.Edit");
        if (!bindings.contains("Mode.Selection")) {
            auto migrate=[&](const char* id,ImGuiKey key) {
                if(bindings.contains(id) && bindings.at(id)==Json::array({label(key)}))
                    bindings.erase(id);
            };
            migrate("Editor.ClearSelection",ImGuiKey_Escape);
            migrate("Spline.Surface",ImGuiKey_S);
            migrate("Picker.Forward",ImGuiKey_W);
            migrate("Picker.Back",ImGuiKey_S);
            migrate("Picker.Left",ImGuiKey_A);
            migrate("Picker.Right",ImGuiKey_D);
            migrate("Picker.Up",ImGuiKey_E);
            migrate("Picker.Down",ImGuiKey_Q);
        }
        std::vector<std::vector<ImGuiKeyChord>> next(commands.size());
        size_t known = 0, skipped = 0;

        // Presence, including an explicit empty array, means user intent.
        // Old profiles gain newly registered commands only after their
        // existing assignments have claimed all overlapping contexts.
        for (bool explicitRow : {true, false}) {
            for (size_t i = 0; i < commands.size(); ++i) {
                const auto& cmd = commands[i];
                if (bindings.contains(cmd.id) != explicitRow) continue;
                auto add = [&](ImGuiKeyChord chord) {
                    if (!validChord(chord) || !canBind(cmd, chord))
                        throw std::runtime_error("Invalid shortcut for " + cmd.id + ".");
                    for (size_t j = 0; j < commands.size(); ++j) {
                        if (i != j && !overlaps(cmd, commands[j])) continue;
                        const auto& row = next[j];
                        if (std::find(row.begin(), row.end(), chord) == row.end()) continue;
                        if (explicitRow)
                            throw std::runtime_error(label(chord) + " conflicts with " + commands[j].id + ".");
                        ++skipped;
                        return;
                    }
                    next[i].push_back(chord);
                };
                if (explicitRow) {
                    ++known;
                    const auto& row = bindings.at(cmd.id);
                    if (!row.is_array()) throw std::runtime_error("Expected a list for " + cmd.id + ".");
                    for (const auto& value : row) add(parseLabel(value.get<std::string>()));
                } else {
                    for (auto chord : cmd.defaults) add(chord);
                }
            }
        }
        for (size_t i = 0; i < commands.size(); ++i) {
            const auto action = commands[i].action;
            if ((action == EditorAction::ConfirmModal || action == EditorAction::CancelModal) && next[i].empty())
                throw std::runtime_error("Keep a shortcut for " + commands[i].name + ".");
        }
        if (!known && !bindings.empty())
            throw std::runtime_error("No registered commands found in this keymap.");
        for (size_t i = 0; i < commands.size(); ++i) commands[i].bindings.swap(next[i]);
        refreshLabels();
        clear();
        profileStatus = skipped ? "Keymap loaded. Some new defaults conflict and were left unassigned."
                                : "Keymap loaded";
        profileError = false;
        return true;
    } catch (const std::exception& e) {
        profileStatus = std::string("Keymap unchanged. ") + e.what();
        profileError = true;
        return false;
    }
}
}
