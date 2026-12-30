#include "editor/mcpDispatcher.h"
#include "editor/editorApp.h"
#include "scene/sceneSerializer.h"
#include <filesystem>
#include <utility>
#include "core/assetInput.h"
#include <stdexcept>

namespace editor {
namespace {
using Json = nlohmann::json;

bool grouped(const std::string& tool, const Json& args) {
    auto op = args.value("op","");
    if (tool=="asset") return op=="instantiate" || op=="duplicate" || op=="assign";
    if (tool=="transform" || tool=="delete") return true;
    if (tool!="create" && tool!="set") return false;
    return op!="field" && op!="material" && op!="distribution" &&
           op!="terrainLayer" && op!="colorLayer";
}

std::string scenePath(const Json& args) {
    namespace fs = std::filesystem;
    const auto name=args.at("path").get<std::string>();
    if (name.empty() || name.size()>110 || name.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")!=std::string::npos ||
        fs::path(name).extension()!=".scene" || name.front()=='.')
        throw std::invalid_argument("Provide a simple filename ending in .scene");
    return "assets/scenes/"+name;
}
}

void McpDispatcher::tick() {
    if (!staged.is_null() && std::chrono::steady_clock::now() >= expires) staged=nullptr;
    if (pendingPath.empty() || app.scene.fileBusy()) return;
    fileError=app.scene.diagnostic();
    if (fileError.empty() && app.scene.currentPath()!=pendingPath)
        fileError="Document transaction did not complete";
    if (replacing && fileError.empty()) namedSelections.clear();
    pendingPath.clear();
}

Json McpDispatcher::document(const Json& args) {
    auto& scene=app.scene;
    const auto op=args.value("op","get");
    if (op=="get" || op=="metadata" || op=="bounds") {
        const auto g=core::SceneSerializer::voxelSettingsOf(scene.registry());
        return {{"ok",true},{"path",scene.currentPath()},{"dirty",scene.isDirty()},
                {"revision",scene.editVersion()},{"busy",scene.fileBusy()},
                {"min",{g.worldMin.x,g.worldMin.y,g.worldMin.z}},
                {"max",{g.worldMax.x,g.worldMax.y,g.worldMax.z}},
                {"operation",operation},{"diagnostic",scene.diagnostic()}};
    }
    if (op=="cancel" || op=="wait") {
        if (!operation || args.at("operation").get<uint64_t>()!=operation)
            throw std::invalid_argument("Unknown or superseded file operation");
        if (op=="cancel" && !pendingPath.empty()) {
            scene.cancelFileTask();
            return {{"ok",true},{"cancelling",operation}};
        }
        if (!pendingPath.empty()) return {{"deferred",true}};
        if (!fileError.empty()) throw std::runtime_error(fileError);
        return document(Json::object());
    }
    if (scene.fileBusy() || !staged.is_null()) throw std::runtime_error("File or transaction busy");
    if (app.terrainPanel.busy() || app.voxelWorld.voxelizeRunning() || !app.voxelWorld.snapshotReady())
        throw std::runtime_error("Wait for terrain edits before changing documents");
    const bool fork=op=="create" && args.value("from","")=="current";
    if ((op=="open" || (op=="create" && !fork)) && scene.isDirty())
        throw std::runtime_error("Save the modified scene first");
    if (op=="create" && !fork) {
        if (args.contains("from") || args.contains("path"))
            throw std::invalid_argument("Use from=current with path to fork, or omit both for empty scene");
        scene.clear();
        if (!scene.diagnostic().empty()) throw std::runtime_error(scene.diagnostic());
        namedSelections.clear();
        app.undoHistory.clear();
        return document(Json::object());
    }
    if (op!="save" && op!="saveAs" && op!="open" && !fork)
        throw std::invalid_argument("Unknown scene operation");
    auto path=op=="save" ? scene.currentPath() : scenePath(args);
    replacing=op=="open";
    if (replacing) scene.beginOpen(path);
    else {
        namespace fs=std::filesystem;
        if (path.empty() || fs::path(path).parent_path()!=fs::path("assets/scenes") ||
            !fs::exists(fs::path(path).parent_path()) ||
            fs::is_symlink(path) || (op!="save" && (fs::exists(core::assetInput(fs::path(path))) || path==scene.currentPath())))
            throw std::invalid_argument("Use Save As with a fresh private scene filename");
        if (op=="save" && !fs::exists(path))
            throw std::invalid_argument("Use Save As before writing a mapped scene");
        scene.beginSave(path);
    }
    if (!scene.fileBusy()) throw std::runtime_error(scene.diagnostic());
    pendingPath=path;
    fileError.clear();
    return {{"ok",true},{"operation",++operation},{"pending",true},{"path",path}};
}

Json McpDispatcher::history(const Json& args) {
    auto& undo=app.undoHistory;
    auto op=args.value("op","get");
    if (op=="get") return {{"ok",true},{"undo",undo.canUndo()},{"redo",undo.canRedo()},
        {"depth",undo.depth()},{"transaction",!staged.is_null()},{"queued",staged.size()}};
    if (op=="cancel") {
        staged=nullptr;
        return {{"ok",true}};
    }
    if (app.scene.fileBusy()) throw std::runtime_error("File operation in progress");
    if (op=="commit" && staged.is_null()) throw std::runtime_error("No transaction");
    if (op!="commit" && !staged.is_null()) throw std::runtime_error("Commit or cancel first");
    if (op=="undo" || op=="redo") {
        if (args.value("family","entity")!="entity") return author("stroke",args);
        if (!(op=="undo"?undo.undo():undo.redo())) throw std::runtime_error("History unavailable");
        return history(Json::object());
    }
    if (op=="begin") {
        baseRevision=app.scene.editVersion();
        groupName=args.value("name","Edit selection");
        staged=Json::array();
        return {{"ok",true}};
    }
    if (op!="batch" && op!="commit") throw std::invalid_argument("Unknown history operation");
    if (op=="commit" && baseRevision!=app.scene.editVersion()) {
        staged=nullptr;
        throw std::runtime_error("Scene changed during transaction. Staged commands discarded");
    }
    auto commands=op=="commit"?std::exchange(staged,Json(nullptr)):args.at("commands");
    auto name=op=="commit"?groupName:args.value("name","Batch edit");
    if (!commands.is_array() || commands.empty() || commands.size()>128 || name.size()>128)
        throw std::invalid_argument("Expected 1..128 commands and name up to 128 bytes");
    Json results=Json::array();
    auto previous=app.scene.selectedIds();
    undo.beginGroup();
    try {
        for (const auto& cmd:commands) {
            const auto tool=cmd.at("tool").get<std::string>();
            const auto& a=cmd.at("args");
            if (!grouped(tool,a)) throw std::invalid_argument("Only reversible entity edits in a group");
            auto result=author(tool,a);
            if (!result.value("ok",false)) throw std::runtime_error(result.value("error","Edit failed"));
            results.push_back(std::move(result));
        }
    } catch (const std::exception& e) {
        const bool restored=undo.finishGroup(name,false);
        app.scene.clearSelection();
        for (auto id:previous) {
            auto entity=app.scene.findByUUID(id);
            if (entity!=entt::null) app.scene.select(entity,true);
        }
        return {{"ok",false},{"error",e.what()},{"index",results.size()},{"rolledBack",restored}};
    }
    undo.finishGroup(name,true);
    return {{"ok",true},{"results",std::move(results)}};
}

Json McpDispatcher::dispatch(const Json& request) {
    const auto tool=request.at("tool").get<std::string>();
    const auto& args=request.at("args");
    const auto ticket=request.value("ticket",uint64_t{});
    if (!args.is_object()) throw std::invalid_argument("Expected object arguments");
    if (tool=="inspect") {
        const auto op=args.value("op","editor");
        if (op=="spatial" || op=="query" || op=="status" || op=="view")
            return spatial(tool,args,ticket);
        if (op=="scene") return {{"ok",true},{"ops",{"get","bounds","open","create","saveAs","save","wait","cancel"}},
            {"path","private filename.scene"},{"from","current to fork"},{"operation","numeric ID for wait/cancel"}};
        if (op=="history") return {{"ok",true},{"ops",{"get","undo","redo","begin","commit","cancel","batch"}},
            {"commands","1..128 entity edits {tool,args}. Begin stages edits until commit"}};
        if (op!="editor" && op!="get") return author(tool,args);
        return {{"ok",true},{"version",ISOLITH_VERSION},{"revision",ISOLITH_REVISION},{"renderer","Native DX12"},
                {"units","metres, Y up, [x,y,z], angles in degrees"},
                {"tools",{"inspect","scene","view","query","select","get","set","create","delete",
                          "transform","asset","stroke","history","status"}},
                {"schemas",{"author","spatial","scene","history"}}};
    }
    if (tool=="status") {
        auto result=spatial(tool,args,ticket);
        if (!result.contains("deferred")) {
            result["operation"]=operation;
            result["filePending"]=!pendingPath.empty();
            if (!fileError.empty()) result["fileError"]=fileError;
        }
        return result;
    }
    if (app.mode!=EditorMode::Edit) throw std::runtime_error("Stop simulation first");
    const auto client=request.value("client","in-process");
    if (!staged.is_null() && client!=owner && tool!="get" && tool!="query")
        throw std::runtime_error("Another client has a pending transaction");
    if (tool=="history" && args.value("op","")=="begin" && staged.is_null()) {
        owner=client;
        expires=std::chrono::steady_clock::now()+std::chrono::minutes(2);
    }
    if (tool=="scene") return document(args);
    if (tool=="history") return history(args);
    if (app.scene.fileBusy()) throw std::runtime_error("Scene file busy");
    if (!staged.is_null() && tool!="get" && tool!="query") {
        if (!grouped(tool,args) || staged.size()>=128)
            throw std::invalid_argument("Only reversible entity edits, at most 128 per transaction");
        staged.push_back({{"tool",tool},{"args",args}});
        return {{"ok",true},{"queued",staged.size()}};
    }
    if (tool=="view" || tool=="query") return spatial(tool,args,ticket);
    return author(tool,args);
}
}
