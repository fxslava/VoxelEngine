#pragma once
#include "core/fields.h"
#include "core/renderContracts.h"
#include "editor/workspace.h"
#include "material/proceduralAssets.h"

namespace editor {
inline bool paintColor(core::fields::Role role) {
    return role==core::fields::Role::Color || role==core::fields::Role::Colormap;
}

// The color row's channel belongs to its optional mask, never its RGB field.
// Only bind a material brush to fields actually consumed by the stack.
inline bool editablePaintLayer(PaintTool tool,const isolith::materials::Assignment& row,
                               const core::fields::Library& db) {
    using namespace core::fields;
    if(!row.enabled || row.locked || row.weight<=0 || !row.field) return false;
    const auto d=db.get(row.field);
    if(!d.id || !d.visible || d.locked) return false;
    if(tool==PaintTool::Terrain)
        return row.asset && !paintColor(d.role) && d.role!=Role::Vegetation &&
               row.channel<unsigned(channels(d.role));
    if(tool!=PaintTool::Colorize || !paintColor(d.role)) return false;
    if(!row.mask) return true;
    const auto mask=db.get(row.mask);
    return mask.id && mask.visible && !paintColor(mask.role) && row.channel<unsigned(channels(mask.role));
}

inline const isolith::materials::Assignment* paintLayer(PaintTool tool,const PrimarySelection& choice,
                                                        const isolith::materials::Stack& stack) {
    if(tool==PaintTool::Mask || !choice.layer) return nullptr;
    for(const auto& row:tool==PaintTool::Terrain ? stack.layers : stack.colors)
        if(row.id==choice.layer) return &row;
    return nullptr;
}

// Own only visualization while the writer is active. Section and isolation
// changes made during painting belong to the user and survive every switch.
struct PaintVisualization {
    using Mode=renderer::ViewportRenderMode;
    bool active=false;
    Mode priorMode=Mode::Lit;
    core::fields::Display display=core::fields::Display::Off;
    float opacity=1;
    bool isolate=true;
    core::fields::Id selected=0;

    Mode apply(Mode mode,core::fields::Overlay& view,bool painting,PaintTool tool,
               const core::fields::Desc& field,unsigned channel) {
        using namespace core::fields;
        if(!painting) {
            if(!active) return mode;
            active=false;
            view.display=display;
            view.opacity=opacity;
            view.isolate=isolate;
            if(display!=Display::Off && isolate && selected) view.selected=selected;
            return priorMode;
        }
        if(!active) {
            active=true;
            priorMode=mode;
            display=view.display;
            opacity=view.opacity;
            isolate=view.isolate;
            selected=view.selected;
        }
        view.visualize(Visualization::Lit);
        if(tool==PaintTool::Mask && field.id && field.visible && !paintColor(field.role)) {
            view.selected=field.id;
            view.opacity=1;
            view.isolate=true;
            view.display=channels(field.role)==1 ? Display::Gray :
                channel<4 ? Display(int(Display::Red)+int(channel)) : Display::Automatic;
        }
        return Mode::Lit;
    }
};
}
