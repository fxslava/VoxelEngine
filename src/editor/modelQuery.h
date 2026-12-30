#pragma once
#include "editor/modelPicking.h"
#include "editor/editorScene.h"
#include "editor/sceneEdits.h"
#include <chrono>
#include <future>

namespace editor {
// A single click captures the scene here. Only immutable sampler state,
// camera values and the retained provider go to the background thread.
class ModelQuery {
public:
    using Factory = std::function<compute::svo::TerrainSampler()>;
    using Action = std::function<void(const modeling::Ray&)>;
    Factory capture;
    float fallbackMetres=20;

    bool busy() const { return task.valid(); }
    void shutdown() {
        if (busy()) task.wait();
        task={};
        finish={};
    }

    void begin(EditorScene& scene, const EditorCamera& camera, float x, float y, Action apply, bool withNormal=false) {
        if(busy() || scene.fileBusy()) return;
        modeling::Ray ray;
        if(!ray.aim(camera,x,y,fallbackMetres)) return;
        const auto edits=editsOf(scene.registry());
        try {
            auto sampler=capture ? capture() : nullptr;
            if(!edits || !sampler) {
                scene.setDiagnostic("Surface sampling is unavailable. Finish the current edit and try again.");
                return;
            }
            const auto grid=edits->terrain().grid();
            if (!(grid.pitch>0)) {
                scene.setDiagnostic("Bind the voxel grid before placing objects.");
                return;
            }
            const auto serial=scene.editVersion(),revision=edits->contentGeneration();
            finish=[&scene,edits,serial,revision,withNormal,apply=std::move(apply)](const auto& result) {
                if(result.inspection!=InspectionPick::capture() || scene.fileBusy() || serial!=scene.editVersion() || editsOf(scene.registry())!=edits ||
                   revision!=edits->contentGeneration()) return;
                if(result.result==compute::svo::TerrainRay::Pending) {
                    scene.setDiagnostic("Surface sampling did not complete. Try again when the scene is ready.");
                    return;
                }
                if(!withNormal) scene.refreshCsgTree();
                apply(result);
            };
            task=std::async(std::launch::async,[ray,grid,withNormal,sample=std::move(sampler)]() mutable {
                ray.cast(grid,sample,withNormal);
                return ray;
            });
        } catch(const std::exception& e) { finish={}; scene.setDiagnostic(e.what()); }
    }

    void poll(EditorScene& scene, bool editing) {
        if(!busy() || task.wait_for(std::chrono::seconds(0))!=std::future_status::ready) return;
        auto apply=std::move(finish);
        try {
            auto result=task.get();
            if(editing) apply(result);
        } catch(const std::exception& e) { scene.setDiagnostic(e.what()); }
    }
private:
    // The callback retains the source until the future has finished.
    Action finish;
    std::future<modeling::Ray> task;
};
}
