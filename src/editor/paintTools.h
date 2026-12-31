#pragma once
#include "core/fields.h"
#include "core/renderContracts.h"
#include "editor/workspace.h"
#include "material/proceduralAssets.h"

namespace editor {
inline bool paintColor(core::fields::Role role) {
    return role==core::fields::Role::Color || role==core::fields::Role::Colormap;
}

inline const auto& paintRows(PaintTool tool,const isolith::materials::Stack& stack) {
    return distributionTool(tool) ? stack.distributions : tool==PaintTool::Terrain ? stack.layers : stack.colors;
}
inline bool surfaceLayer(uint64_t id,const isolith::materials::Stack& stack) {
    for(const auto& row:stack.surfaces) if(row.id==id) return true;
    return false;
}
inline uint64_t paintField(PaintTool tool,const isolith::materials::Assignment& row) {
    return tool==PaintTool::VegetationColor ? row.vegetationColor : row.field;
}
inline void selectPaintLayer(Workspace& w,PaintTool tool,const isolith::materials::Assignment& row) {
    w.chooseLayer(row.id,paintField(tool,row),colorTool(tool) ? 0 : row.channel,row.locked);
}

// The color row's channel belongs to its optional mask, never its RGB field.
// Only bind a material brush to fields actually consumed by the stack.
template<class Database>
bool editablePaintLayer(PaintTool tool,const isolith::materials::Assignment& row,const Database& db,
                        const isolith::materials::Stack& stack=isolith::materials::current()) {
    using namespace core::fields;
    const auto field=paintField(tool,row);
    if(!row.enabled || row.locked || row.weight<=0 || !field) return false;
    const auto d=db.get(field);
    if(!d.id || !d.visible || d.locked) return false;
    if(distributionTool(tool)) {
        if(row.asset || row.uri.empty()) return false;
        if(tool==PaintTool::Density) return !paintColor(d.role) && row.channel<unsigned(channels(d.role));
        if(!paintColor(d.role)) return false;
        if(!row.field) return true;
        const auto mask=db.get(row.field);
        return mask.id && mask.visible && !paintColor(mask.role) && row.channel<unsigned(channels(mask.role));
    }
    if(tool==PaintTool::Terrain) {
        if(paintColor(d.role) || d.role==Role::Vegetation || row.channel>=unsigned(channels(d.role)))
            return false;
        if(surfaceLayer(row.id,stack)) return true;
        if(!row.asset) return false;
        // Imported stacks can exceed the editable layer limit. Match the
        // first eight enabled, visible assignments packed by StackUpload.
        if(stack.layers.size()>isolith::materials::maxLayers) {
            unsigned active=0;
            for(const auto& other:stack.layers) {
                if(other.id==row.id) break;
                if(!other.enabled || !other.field || other.weight<=0) continue;
                const auto mask=db.get(other.field);
                if(mask.id && mask.visible && other.channel<unsigned(channels(mask.role)) &&
                   ++active>=isolith::materials::maxLayers) return false;
            }
        }
        return true;
    }
    if(tool!=PaintTool::Colorize || !paintColor(d.role)) return false;
    if(!row.mask) return true;
    const auto mask=db.get(row.mask);
    return mask.id && mask.visible && !paintColor(mask.role) && row.channel<unsigned(channels(mask.role));
}

inline const isolith::materials::Assignment* paintLayer(PaintTool tool,const PrimarySelection& choice,
                                                        const isolith::materials::Stack& stack) {
    if(tool==PaintTool::Mask || !choice.layer) return nullptr;
    if(tool==PaintTool::Terrain)
        for(const auto& row:stack.surfaces) if(row.id==choice.layer) return &row;
    for(const auto& row:paintRows(tool,stack))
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
        // An external render-mode request during a gesture takes effect on
        // release of this writer, without hiding its field in the meantime.
        if(mode!=Mode::Lit) priorMode=mode;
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
