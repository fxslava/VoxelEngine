#include "editor/panels/splineEditor.h"
#include "editor/panels/parameterHandle.h"
#include "compute/svo/splineField.h"
#include "editor/commands/editorUndo.h"
#include "editor/input/editorShortcuts.h"
#include "editor/modelQuery.h"
#include "editor/sceneEdits.h"

#include <ImGuizmo.h>
#include <algorithm>
#include <cmath>

namespace editor {
namespace {
using namespace DirectX;
using Action = EditorAction;
using Profile = core::SplineProfile;
using compute::svo::SplineSweep;
constexpr ImU32 ink = IM_COL32(13, 22, 32, 235);
constexpr ImU32 cyan = IM_COL32(68, 227, 247, 255);
constexpr ImU32 gold = IM_COL32(255, 195, 66, 255);
constexpr ImU32 pink = IM_COL32(248, 119, 190, 255);
constexpr ImU32 green = IM_COL32(118, 236, 145, 255);
constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
constexpr size_t limit = 65536;
constexpr float gizmoPixels = 90.f;

XMFLOAT3 add(XMFLOAT3 a, XMFLOAT3 b, float factor = 1.f) {
    return {a.x + b.x*factor, a.y + b.y*factor, a.z + b.z*factor};
}

ImVec2 delta(ImVec2 a, ImVec2 b) { return {a.x-b.x, a.y-b.y}; }
float dot(ImVec2 a, ImVec2 b) { return a.x*b.x+a.y*b.y; }

bool validSource(const compute::svo::CsgTree& tree, uint64_t id) {
    bool found = false;
    for (auto child : tree.subtree(id)) {
        auto* n = tree.find(child);
        if (!n || n->isLayer || n->kind == core::VoxelPrimitiveKind::Spline) return false;
        found |= n->isPrimitive;
    }
    return found;
}
}

void SplineEditor::initialize(EditorScene* editorScene, EditorUndo* history, EditorCamera* view,
                              ModelQuery& sampler, EditorShortcuts& shortcuts) {
    scene = editorScene;
    undo = history;
    camera = view;
    query = &sampler;
    keys = &shortcuts;
}

bool SplineEditor::selected(uint32_t i) const {
    return std::find(selection.begin(), selection.end(), i) != selection.end();
}

void SplineEditor::finish() {
    endDrag();
    tangentSelected = false;
    editing = false;
    draft.reset();
    ++generation;
}

SplineEditor::Spline* SplineEditor::target() {
    auto* spline = scene && scene->hasSelection()
        ? scene->registry().try_get<Spline>(scene->selection()) : nullptr;
    const auto id = spline ? scene->uuidOf(scene->selection()) : 0;
    if (owner != id) {
        endDrag();
        if (owner && !id) finish();
        owner = id;
        draft.reset();
        selection.clear();
        tangentSelected = false;
        if (spline && !spline->points.empty()) selection.push_back(0);
        ++generation;
    }
    if (spline)
        selection.erase(std::remove_if(selection.begin(),selection.end(),
            [spline](auto i){ return i >= spline->points.size(); }),selection.end());
    if (!spline || !spline->smooth || selection.empty()) tangentSelected = false;
    return spline;
}

void SplineEditor::toggle() {
    if (editing) { finish(); return; }
    if (!scene || !camera || !undo || scene->fileBusy()) return;
    if (target() && scene->locked(scene->selection())) {
        scene->setDiagnostic("Unlock this spline before editing points.");
        return;
    }
    editing = true;
}

void SplineEditor::icon(ImVec2 p, float size, ImU32 color) {
    auto* draw = ImGui::GetWindowDrawList();
    const ImVec2 a{p.x+.16f*size,p.y+.78f*size}, b{p.x+.84f*size,p.y+.22f*size};
    draw->AddBezierCubic(a, {a.x,p.y-.1f*size}, {b.x,p.y+1.1f*size}, b, color, 1.8f);
    for (auto point : {a,b}) {
        draw->AddCircleFilled(point, size*.145f, color);
        draw->AddCircleFilled(point, size*.065f, ink);
    }
}

bool SplineEditor::toolbar() {
    const float h = ImGui::GetFrameHeight();
    if (editing) ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(20, 116, 128, 255));
    const bool clicked = ImGui::Button("##Spline", {h+4,h});
    if (editing) ImGui::PopStyleColor();
    auto p = ImGui::GetItemRectMin();
    icon({p.x+5,p.y+3}, h-6, editing ? cyan : ImGui::GetColorU32(ImGuiCol_Text));
    ImGui::SetItemTooltip("Draw or edit spline    %s\nSelect a spline to edit it or click two positions to begin a path.",
                          keys->labelFor(Action::SplineEdit));
    if (clicked) toggle();
    ImGui::SameLine();
    if (editing) {
        ImGui::Checkbox("Surface", &surface);
        ImGui::SetItemTooltip("Snap new points to the visible surface    %s", keys->labelFor(Action::SplineSurface));
        ImGui::SameLine();
        if (!surface) {
            ImGui::SetNextItemWidth(86);
            ImGui::DragFloat("##Depth", &query->fallbackMetres, .25f, .1f, 10000.f, "%.1f m", clamp);
            ImGui::SetItemTooltip("Free placement depth from the camera");
            ImGui::SameLine();
        }
    }
    return clicked;
}

void SplineEditor::edit(Spline& spline, const Spline& previous, const char* label) {
    undo->recordChangeById(owner, previous, spline, label);
    scene->markDirty();
}

void SplineEditor::place(Vec point, bool move) {
    tangentSelected = false;
    auto* spline = target();
    if (!spline) {
        if (move) return;
        if (!draft) {
            draft = point;
            draftVersion = scene->editVersion();
            return;
        }
        if (!scene->canAddNodes(2,true)) {
            scene->setDiagnostic("No space for a spline and its procedural layer.");
            return;
        }
        if (draftVersion != scene->editVersion()) { draft.reset(); return; }
        auto end = add(point,*draft,-1);
        if (std::hypot(end.x,end.y,end.z)<.001f) return;
        auto entity = scene->instantiateCsgPrimitive(core::VoxelPrimitiveKind::Spline, "Spline", *draft);
        if (entity == entt::null) return;
        auto& path = scene->registry().get<Spline>(entity);
        path.points = {core::SplinePoint{},core::SplinePoint{end}};
        auto layer = scene->wrapInProceduralLayer(entity);
        if (layer == entt::null) {
            scene->destroyEntity(entity);
            scene->setDiagnostic("Could not create the spline layer.");
            return;
        }
        auto& order = scene->registry().get<core::ProceduralLayerComponent>(layer).layerOrder;
        for (const auto& n : scene->csgTree().nodes())
            if (n.isProceduralLayer && n.layerOrder >= order)
                order = n.layerOrder == INT32_MAX ? INT32_MAX : n.layerOrder + 1;
        undo->recordCreateWrapped(entity, layer, "Draw spline");
        scene->select(entity);
        target();
        selection = {1};
        return;
    }
    if (scene->locked(scene->selection()) || spline->points.empty()) return;
    const auto* transform = scene->csgTree().globalTransform(owner);
    if (!transform || transform->singular) return;
    const Vec local = compute::svo::affineTransformPoint(transform->worldToObject,point);
    auto previous = *spline;
    if (move) {
        if (selection.empty()) return;
        auto offset = add(local,spline->points[primary()].position,-1);
        for (auto i : selection) spline->points[i].position = add(spline->points[i].position,offset);
    } else {
        if (spline->points.size() >= limit) return;
        auto next = spline->points.back();
        next.position = local;
        next.tangent = {};
        selection = {uint32_t(spline->points.size())};
        spline->points.push_back(next);
    }
    edit(*spline, previous, move ? "Place spline points" : "Append spline point");
}

void SplineEditor::requestPlacement(bool move) {
    if (!camera || query->busy() || size.x<=0 || size.y<=0) return;
    auto mouse = delta(ImGui::GetIO().MousePos,origin);
    const float x = 2*mouse.x/size.x-1, y = 1-2*mouse.y/size.y;
    if (surface) {
        query->begin(*scene, *camera, x, y,
            [this, move, serial = generation, entity = scene->selection()](const modeling::Ray& ray) {
                if (editing && serial == generation && entity == scene->selection()) place(ray.point, move);
            });
    } else {
        modeling::Ray ray;
        if (ray.aim(*camera,x,y,query->fallbackMetres)) place(ray.point,move);
    }
}

void SplineEditor::erase(Spline& spline) {
    if (selection.empty() || spline.points.size() - selection.size() < (spline.closed ? 3u : 2u)) {
        scene->setDiagnostic("Keep at least two points on an open spline or three on a closed loop.");
        return;
    }
    auto previous = spline;
    std::sort(selection.begin(),selection.end());
    spline.points.clear();
    for (uint32_t i = 0; i < previous.points.size(); ++i)
        if (!std::binary_search(selection.begin(),selection.end(),i))
            spline.points.push_back(previous.points[i]);
    selection = {std::min(selection.front(),uint32_t(spline.points.size()-1))};
    tangentSelected = false;
    edit(spline,previous,"Delete spline points");
}

void SplineEditor::reverse(Spline& spline) {
    auto previous = spline;
    std::reverse(spline.points.begin(),spline.points.end());
    for (auto& p : spline.points) {
        p.tangent = {-p.tangent.x,-p.tangent.y,-p.tangent.z};
        p.roll = -p.roll;
    }
    for (auto& i : selection) i = uint32_t(spline.points.size()-1-i);
    edit(spline,previous,"Reverse spline");
}

void SplineEditor::insert(Spline& spline, uint32_t span, float t) {
    if (spline.points.size() < 2 || spline.points.size() >= limit || span >= spline.points.size()) return;
    auto previous = spline;
    const auto next = (span+1) % uint32_t(spline.points.size());
    if (!next && !spline.closed) return;
    const auto& a = previous.points[span];
    const auto& b = previous.points[next];
    core::SplinePoint p;
    t = std::clamp(t,.001f,.999f);
    const float u = t*t*(3-2*t);
    p.width = a.width+(b.width-a.width)*u;
    p.height = a.height+(b.height-a.height)*u;
    p.radius = a.radius+(b.radius-a.radius)*u;
    p.roll = a.roll+(b.roll-a.roll)*u;
    const float f = spline.smooth ? u : t;
    p.position = add(add({},a.position,1-f), b.position,f);
    if (spline.smooth) {
        p.position = add(p.position,SplineSweep::tangent(spline,span),t*(1-t)*(1-t));
        p.position = add(p.position,SplineSweep::tangent(spline,next),-t*t*(1-t));
    }
    spline.points.insert(spline.points.begin()+span+1,p);
    selection = {span+1};
    tangentSelected = false;
    edit(spline,previous,"Insert spline point");
}

void SplineEditor::endDrag(bool cancel) {
    if (translating) {
        // ImGuizmo owns an internal drag until mouse-up. Release it explicitly
        // when Escape, loss of focus or a selection change ends the gesture.
        ImGuizmo::Enable(false);
        ImGuizmo::Enable(true);
        translating = false;
    }
    if (vistaHandle) {
        if (auto provider=vistaSource.lock()) provider->terrain().releaseVista(vistaHandle);
        vistaHandle=0;
        vistaSource.reset();
    }
    if (before) {
        const auto entity = scene->findByUUID(owner);
        auto* path = entity == entt::null ? nullptr : scene->registry().try_get<Spline>(entity);
        if (path && cancel) {
            *path = std::move(*before);
            scene->markDirty();
        } else if (path) {
            undo->recordChangeById(owner,*before,*path,"Drag spline handles");
        }
    }
    before.reset();
    gesture = {};
}

void SplineEditor::drag(Spline& spline) {
    if (gesture.index >= spline.points.size() || dragKey == ImGuiKey_None || !ImGui::IsKeyDown(dragKey)
        || ImGui::GetIO().AppFocusLost || scene->fileBusy() || scene->locked(scene->selection())) {
        endDrag();
        return;
    }
    const auto mouse = delta(ImGui::GetIO().MousePos,press);
    if (!before && dot(mouse,mouse)<4.f) return;
    if (before && ImGui::GetIO().MouseDelta.x==0 && ImGui::GetIO().MouseDelta.y==0) return;
    // At fixed clip W the screen displacement is linear, even with a scaled
    // transform hierarchy. Transform the delta, avoiding far-field subtraction.
    const auto displacement = XMVectorSet(2*mouse.x/size.x,-2*mouse.y/size.y,0,0);
    Vec offset;
    XMStoreFloat3(&offset, XMVector3TransformNormal(XMVectorScale(displacement,gesture.depth),
                                                   XMLoadFloat4x4(&screenToObject)));
    applyDrag(spline,offset,mouse);
}

void SplineEditor::applyDrag(Spline& spline, Vec offset, ImVec2 mouse) {
    if (!before) before = spline;
    if (spline.points.size()!=before->points.size()) { endDrag(); return; }
    using parameter::Kind;
    const float change=dot(mouse,gesture.axis)/std::max(1.f,dot(gesture.axis,gesture.axis));
    for (auto index : selection) {
        const auto& old = before->points[index];
        auto& p = spline.points[index];
        if (gesture.part==Part::Knot) p.position=parameter::pointDrag(Kind::Point,old.position,offset);
        if (gesture.part==Part::Tangent)
            p.tangent=parameter::pointDrag(Kind::Direction,SplineSweep::tangent(*before,index),offset,3.f);
        if (gesture.part==Part::Roll) p.roll=parameter::profileDrag(Kind::Angle,old.roll,mouse.x*.5f,rollSnap);
        if (gesture.part==Part::Width || gesture.part==Part::Height) {
            if (spline.profile==Profile::Circle) p.radius=parameter::profileDrag(Kind::Radius,old.radius,change,profileSnap);
            else if (gesture.part==Part::Width) p.width=parameter::profileDrag(Kind::Profile,old.width,change,profileSnap);
            else p.height=parameter::profileDrag(Kind::Profile,old.height,change,profileSnap);
        }
    }
    // Refine the handle neighbourhood during direct manipulation. Long
    // curves retain normal streaming outside the edit, including on release.
    const auto* frame=scene->csgTree().globalTransform(owner);
    if (auto provider=editsOf(scene->registry()); provider && frame && !frame->singular) {
        const auto& knot=spline.points[gesture.index];
        auto p=compute::svo::affineTransformPoint(frame->objectToWorld,knot.position);
        const float reach=std::max({knot.radius,knot.width*.5f,knot.height*.5f})*
            std::max(spline.scale.x,spline.scale.y)+std::hypot(spline.offset.x,spline.offset.y);
        const double r=std::clamp(reach*frame->maxScale+2.f,2.f,48.f);
        compute::svo::VistaRequest request{owner,{{p.x-r,p.y-r,p.z-r},{p.x+r,p.y+r,p.z+r}},0,0};
        auto& store=provider->terrain();
        if (!vistaHandle || !store.updateVista(vistaHandle,request)) {
            if (auto old=vistaSource.lock()) old->terrain().releaseVista(vistaHandle);
            vistaSource=provider;
            vistaHandle=store.registerVista(request);
        }
    }
    scene->markDirty();
}

SplineEditor::Vec SplineEditor::pivot(const Spline& spline) const {
    if (tangentSelected)
        return add(spline.points[primary()].position,SplineSweep::tangent(spline,primary()),1.f/3);
    XMVECTOR sum = XMVectorZero();
    for (auto index : selection)
        sum = XMVectorAdd(sum, XMLoadFloat3(&spline.points[index].position));
    Vec center;
    XMStoreFloat3(&center,XMVectorScale(sum,1.f/float(selection.size())));
    return center;
}

void SplineEditor::translate(const XMFLOAT4X4& view, const XMFLOAT4X4& projection,
                             bool hovered, bool local, float snap) {
    if (selection.empty() || (dragging() && !translating) || query->busy()) return;
    auto* spline = scene->registry().try_get<Spline>(scene->selection());
    const auto& tree = scene->csgTree();
    const auto* frame = tree.globalTransform(owner);
    if (!spline || !frame || frame->singular) {
        endDrag();
        return;
    }

    if (!translating && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        // Respect point toggles, insertion and custom bindings. A click on a
        // specialized handle still picks that handle when it crosses an axis.
        const auto chord = ImGuiKey_MouseLeft | ImGui::GetIO().KeyMods;
        const auto& bindings = keys->find("Spline.Point")->bindings;
        if (!hovered || std::find(bindings.begin(),bindings.end(),chord)==bindings.end()) return;
        if (hit.part==Part::Width || hit.part==Part::Height || hit.part==Part::Roll ||
            (hit.part==Part::Tangent && !tangentSelected) ||
            (hit.part==Part::Knot && (!selected(hit.index) || tangentSelected))) return;
    }

    // Keep ImGuizmo's pick ray near zero even kilometres from world origin.
    // Its translation then represents cumulative world motion from mouse-down.
    const Vec center = pivot(*spline);
    if (!translating) dragOrigin = center;
    const auto object = compute::svo::affineToMatrix(frame->objectToWorld);
    const auto anchor = XMLoadFloat3(&dragOrigin);
    auto relativeView = XMLoadFloat4x4(&view);
    relativeView.r[3] = XMVector3Transform(anchor, object * relativeView);
    XMFLOAT4X4 cameraView, model;
    XMStoreFloat4x4(&cameraView,relativeView);

    // The local triad needs orthogonal axes for ImGuizmo's plane picking
    // and snapping. Compose rotations alone, leaving scale and shear in the
    // full inverse affine used to convert the resulting displacement.
    auto axes = XMMatrixIdentity();
    if (local) {
        for (auto* node=tree.find(owner); node && !node->isLayer; node=tree.find(node->parent))
            if (const auto* tf=scene->registry().try_get<core::transform>(node->entity))
                axes *= XMMatrixRotationQuaternion(tf->getRotationQuaternion());
    }
    axes.r[3] = XMVectorSetW(XMVector3TransformNormal(XMLoadFloat3(&center)-anchor,object),1.f);
    XMStoreFloat4x4(&model,axes);
    const auto clip = XMVector4Transform(axes.r[3],relativeView * XMLoadFloat4x4(&projection));
    if (!translating && (XMVectorGetW(clip)<=.01f || XMVectorGetZ(clip)<.001f)) return;

    const float steps[] = {snap,snap,snap};
    ImGuizmo::PushID("SplineTranslation");
    ImGuizmo::AllowAxisFlip(false);
    const float extent = 2*gizmoPixels/std::max(size.x,size.y);
    ImGuizmo::SetGizmoSizeClipSpace(extent);
    // ImGuizmo 1.9 compares projected plane area to AxisLimit and axis
    // length to PlaneLimit. Scale both with the fixed-pixel gizmo so its
    // planes stay visible on 4K viewports, then restore library defaults.
    ImGuizmo::SetAxisLimit(.2f*extent*extent);
    ImGuizmo::SetPlaneLimit(.2f*extent);
    ImGuizmo::Manipulate(&cameraView._11,&projection._11,ImGuizmo::TRANSLATE,
                         local ? ImGuizmo::LOCAL : ImGuizmo::WORLD,
                         &model._11,nullptr,snap>0 ? steps : nullptr);
    const bool usingNow = ImGuizmo::IsUsing();
    ImGuizmo::SetAxisLimit(.0025f);
    ImGuizmo::SetPlaneLimit(.02f);
    ImGuizmo::SetGizmoSizeClipSpace(.1f);
    ImGuizmo::AllowAxisFlip(true);
    ImGuizmo::PopID();

    if (!translating) {
        if (usingNow) {
            gesture = {tangentSelected ? Part::Tangent : Part::Knot,primary()};
            translating = true;
        }
        return;
    }

    const auto mouse = ImGui::GetIO().MouseDelta;
    if ((mouse.x || mouse.y) && ImGui::IsMousePosValid()) {
        const auto displacement = XMLoadFloat4x4(&model).r[3];
        const auto offset = XMVector3TransformNormal(displacement,
                            compute::svo::affineToMatrix(frame->worldToObject));
        if (!XMVector3IsNaN(offset) && !XMVector3IsInfinite(offset) &&
            (before || !XMVector3Equal(offset,XMVectorZero()))) {
            Vec move;
            XMStoreFloat3(&move,offset);
            applyDrag(*spline,move,{});
        }
    }
    if (!usingNow) endDrag();
}

void SplineEditor::route() {
    if (keys->consume(Action::SplineEdit)) { toggle(); return; }
    if (!editing) return;
    if (keys->consume(Action::SplineFinish) || keys->isTriggered(Action::GizmoTranslate)
        || keys->isTriggered(Action::GizmoRotate) || keys->isTriggered(Action::GizmoScale)
        || keys->isTriggered(Action::Activate) || keys->isTriggered(Action::ActivatePaint)) {
        finish();
        return;
    }
    if (keys->consume(Action::SplineSurface)) surface = !surface;
    auto* spline = target();
    if (!editing || scene->fileBusy() || dragging() || query->busy()) return;
    if (spline && scene->locked(scene->selection())) { finish(); return; }

    if (spline && keys->consume(Action::SplineDelete)) { erase(*spline); return; }
    if (spline && keys->consume(Action::SplineReverse)) { reverse(*spline); return; }
    if (spline && keys->consume(Action::SplineClose) && spline->points.size()>=3) {
        auto previous = *spline;
        spline->closed = !spline->closed;
        edit(*spline, previous, "Toggle closed spline");
        return;
    }
    if (keys->consume(Action::SplineInsert)) {
        if (spline && hit.part==Part::Span) insert(*spline,hit.index,hit.t);
        else if (spline) requestPlacement(true);
        return;
    }
    const bool multiple = keys->consume(Action::SplineTogglePoint);
    if (!multiple && !keys->consume(Action::SplinePoint)) return;
    if (hit.part==Part::None || !spline) {
        if (!multiple) requestPlacement(false);
        return;
    }
    if (hit.part==Part::Span) {
        tangentSelected = false;
        selection = {hit.index,(hit.index+1)%uint32_t(spline->points.size())};
        return;
    }
    if (multiple) {
        if (hit.part!=Part::Knot) return;
        tangentSelected = false;
        auto at = std::find(selection.begin(),selection.end(),hit.index);
        if (at!=selection.end()) selection.erase(at);
        else selection.push_back(hit.index);
        return;
    }
    tangentSelected = hit.part==Part::Tangent;
    if (!selected(hit.index)) selection = {hit.index};
    else {
        const auto at = std::find(selection.begin(),selection.end(),hit.index);
        std::rotate(at,at+1,selection.end());
    }
    press = ImGui::GetIO().MousePos;
    for (auto chord : keys->find("Spline.Point")->bindings) {
        auto key = ImGuiKey(chord & ~ImGuiMod_Mask_);
        if (ImGui::IsKeyPressed(key,false) && (chord & ImGuiMod_Mask_)==ImGui::GetIO().KeyMods) {
            gesture = hit;
            dragKey = key;
            break;
        }
    }
}

namespace {
// March the *same* slice sampler as the density field. A radial outline would
// silently discard holes, islands and concave cuts in a user-defined section.
template<class Line>
void customOutline(const compute::svo::CsgNode& node, const compute::svo::SplineFrame& f,
                   const core::VoxelSplineComponent& spline, Line line) {
    if (!node.slice) return;
    constexpr int n = 48;
    constexpr float step = 2.1f/n;
    float row[n+1]{}, next[n+1]{};
    auto sample = [&](float* dst, float y) {
        for (int i=0;i<=n;++i) dst[i] = node.slice->sample(i*step-1.05f,y);
    };
    sample(row,-1.05f);
    for (int j=0;j<n;++j) {
        const float y = j*step-1.05f;
        sample(next,y+step);
        for (int i=0;i<n;++i) {
            const float x = i*step-1.05f;
            const float d[] = {row[i],row[i+1],next[i+1],next[i]};
            const ImVec2 corners[] = {{x,y},{x+step,y},{x+step,y+step},{x,y+step}};
            XMFLOAT3 edge[4];
            unsigned count = 0;
            for (int a=0;a<4;++a) {
                const int b = (a+1)%4;
                if ((d[a]<0)==(d[b]<0)) continue;
                float t = d[a]/(d[a]-d[b]);
                auto span = delta(corners[b],corners[a]);
                auto u = f.halfWidth*(corners[a].x+span.x*t)+spline.offset.x;
                auto v = f.halfHeight*(corners[a].y+span.y*t)+spline.offset.y;
                edge[count++] = add(add(f.center,f.right,u),f.up,v);
            }
            if (count==4 && (node.slice->sample(x+step*.5f,y+step*.5f)<0)!=(d[0]<0))
                std::swap(edge[1],edge[3]);
            for (unsigned k=1; k<count; k+=2) line(edge[k-1],edge[k]);
        }
        std::copy(next,next+n+1,row);
    }
}
}

void SplineEditor::overlay(FXMMATRIX viewProjection, ImVec2 topLeft, ImVec2 extent, bool hovered,
                           float distanceStep,float angleStep) {
    if(!dragging()) {
        profileSnap=distanceStep;
        rollSnap=angleStep;
    }
    hit = {};
    tangentPoint = {};
    for (auto& point : scalarPoints) point = {};
    origin = topLeft;
    size = extent;
    auto* spline = target();
    if (!scene || !undo) return;
    if (editing && spline && scene->locked(scene->selection())) finish();
    if (draft && draftVersion!=scene->editVersion()) draft.reset();
    if (spline && dragging()) {
        if (ImGui::IsKeyPressed(ImGuiKey_Escape,false)) endDrag(true);
        else if (ImGui::GetIO().AppFocusLost || scene->fileBusy() ||
                 gesture.index>=spline->points.size()) endDrag(true);
        else if (!translating) drag(*spline);
    }
    if (!editing && !scene->hasSelection()) return;

    auto* draw = ImGui::GetWindowDrawList();
    const auto mouse = ImGui::GetIO().MousePos;
    draw->PushClipRect(origin,{origin.x+size.x,origin.y+size.y},true);
    auto project = [&](XMMATRIX const& matrix, Vec point, ImVec2& result) {
        const auto p = XMVector3Transform(XMLoadFloat3(&point),matrix);
        const float w = XMVectorGetW(p);
        if (w<=.01f) return 0.f;
        result = {origin.x+size.x*.5f*(1+XMVectorGetX(p)/w),
                  origin.y+size.y*.5f*(1-XMVectorGetY(p)/w)};
        return w;
    };
    if (draft) {
        ImVec2 p;
        if (project(viewProjection,*draft,p)) {
            draw->AddCircleFilled(p,6,gold);
            if (hovered) draw->AddLine(p,mouse,cyan,1.5f);
        }
    }
    const auto& tree = scene->csgTree();
    for (auto& node : tree.nodes()) {
        if (!node.sweep) continue;
        auto* ancestor = &node;
        while (ancestor && !scene->isSelected(ancestor->entity)) ancestor = tree.find(ancestor->parent);
        if (!ancestor) continue;
        auto* transform = tree.globalTransform(node.uuid);
        if (!transform || transform->singular) continue;
        auto matrix = compute::svo::affineToMatrix(transform->objectToWorld)*viewProjection;
        const auto& path = node.sweep->parameters();
        const bool activePath = editing && spline && owner==node.uuid;
        if (activePath && !dragging()) XMStoreFloat4x4(&screenToObject,XMMatrixInverse(nullptr,matrix));

        auto line = [&](Vec a, Vec b, ImU32 color, float weight=1.5f) {
            ImVec2 p,q;
            if (project(matrix,a,p) && project(matrix,b,q)) draw->AddLine(p,q,color,weight);
        };
        auto frames = node.sweep->preview();
        float best = 64.f;
        for (size_t i=1;i<frames.size();++i) {
            const auto& a = frames[i-1];
            const auto& b = frames[i];
            ImVec2 p,q;
            const float wp = project(matrix,a.center,p), wq = project(matrix,b.center,q);
            if (!wp || !wq) continue;
            const auto span = delta(q,p);
            const float t = std::clamp(dot(delta(mouse,p),span)/std::max(.001f,dot(span,span)),0.f,1.f);
            const auto v = delta(mouse,{p.x+t*span.x,p.y+t*span.y});
            bool over = activePath && hovered && dot(v,v)<best && !dragging();
            if (over) {
                best = dot(v,v);
                const float along = t*wp/(wq*(1-t)+t*wp);
                hit = {Part::Span,a.span,a.t+along*((a.span==b.span?b.t:1.f)-a.t)};
            }
            const bool focus = activePath && selected(a.span);
            draw->AddLine(p,q,ink,4.5f);
            draw->AddLine(p,q,over || focus ? gold : cyan,over || focus ? 3.f : 2.f);
        }
        const uint32_t count = uint32_t(path.points.size());
        for (uint32_t i=0;i<count;++i) {
            ImVec2 p;
            const float depth = project(matrix,path.points[i].position,p);
            if (!depth) continue;
            const bool focus = activePath && selected(i);
            const bool main = focus && i==primary();
            if (main || (path.profile!=Profile::Custom && (count<24 || i==0 || i==count-1))) {
                const auto f = node.sweep->controlFrame(i);
                auto contour = [&](Vec a,Vec b){ line(a,b,main ? gold : IM_COL32(97,211,235,150)); };
                if (path.profile==Profile::Custom) customOutline(node,f,path,contour);
                else {
                    auto ring = node.sweep->outline(f);
                    for (size_t j=0;j<ring.size();++j) contour(ring[j], ring[(j+1)%ring.size()]);
                }
            }
            if (!activePath) continue;
            auto handle = [&](Part part, ImVec2 at, float w, ImVec2 axis, ImU32 color, float radius) {
                auto d = delta(mouse,at);
                bool over = hovered && dot(d,d)<100.f && !dragging();
                if (over) hit = {part,i,.5f,axis,w};
                draw->AddCircleFilled(at,radius+2,ink);
                const bool captured=dragging() && gesture.index==i && gesture.part==part;
                draw->AddCircleFilled(at,radius,captured ? gold : over ? IM_COL32_WHITE : color);
                if(captured) {
                    draw->AddCircle(at,radius+4,gold,18,1.5f);
                    const auto& point=spline->points[i];
                    if(part==Part::Roll) ImGui::SetTooltip("Roll  %.2f deg",point.roll);
                    else if(part==Part::Width || part==Part::Height) {
                        if(path.profile==Profile::Circle) ImGui::SetTooltip("Radius  %.3f m",point.radius);
                        else ImGui::SetTooltip("Profile  %.3f x %.3f m",point.width,point.height);
                    } else {
                        const bool tangent=part==Part::Tangent;
                        const auto value=tangent ? SplineSweep::tangent(*spline,i) : point.position;
                        ImGui::SetTooltip("%s  %.3f  %.3f  %.3f m",tangent?"Tangent":"Point",
                                          value.x,value.y,value.z);
                    }
                }
            };
            if (main) {
                const auto frame = node.sweep->controlFrame(i);
                const auto center = add(add(frame.center,frame.right,path.offset.x),frame.up,path.offset.y);
                ImVec2 gizmo = p;
                project(matrix,pivot(*spline),gizmo);
                // Give the axes and plane squares room even when a small
                // profile would put all four grips on top of the gizmo.
                ImVec2 placed[4];
                unsigned grips = 0;
                auto grip = [&](ImVec2 at, ImVec2 fallback) {
                    auto fits = [&](ImVec2 point) {
                        if (point.y<origin.y+88 || point.y>origin.y+size.y-46 ||
                            point.x<origin.x+12 || point.x>origin.x+size.x-36) return false;
                        for (unsigned j=0;j<grips;++j) {
                            auto d = delta(point,placed[j]);
                            if (dot(d,d)<900.f) return false;
                        }
                        return true;
                    };
                    const auto d = delta(at,gizmo);
                    constexpr float distance = gizmoPixels + 28.f;
                    if (dot(d,d)<distance*distance || !fits(at)) {
                        const float angle = std::atan2(fallback.y,fallback.x);
                        for (int j=0;j<24;++j) {
                            const float a = angle + (j%2 ? -1 : 1)*((j+1)/2)*XM_PI/12;
                            ImVec2 trial{p.x+distance*std::cos(a),p.y+distance*std::sin(a)};
                            const auto gap = delta(trial,gizmo);
                            if (dot(gap,gap)>gizmoPixels*gizmoPixels && fits(trial)) {
                                at = trial;
                                break;
                            }
                        }
                    }
                    placed[grips++] = at;
                    return at;
                };
                auto control = [&](Part part, Vec position, ImU32 color, const char* text, ImVec2 fallback) {
                    ImVec2 at,from;
                    const float w = project(matrix,position,at);
                    if (!w || !project(matrix,part==Part::Tangent ? frame.center : center,from)) return;
                    const auto axis = delta(at,from);
                    if (part!=Part::Tangent || !tangentSelected)
                        at = grip(at,dot(axis,axis)<625.f ? fallback : axis);
                    if (part==Part::Tangent) tangentPoint = at;
                    else scalarPoints[part==Part::Width ? 0 : 1] = at;
                    draw->AddLine(from,at,color,1.75f);
                    handle(part,at,w,delta(at,from),color,5);
                    draw->AddText({at.x+8,at.y-8},color,text);
                };
                if (path.smooth) {
                    const auto t = SplineSweep::tangent(path,i);
                    control(Part::Tangent,add(frame.center,t,1.f/3),pink,"T",{-42,-20});
                }
                control(Part::Width,add(center,frame.right,frame.halfWidth),cyan,
                        path.profile==Profile::Circle?"R":"W",{38,0});
                control(Part::Height,add(center,frame.up,frame.halfHeight),green,
                        path.profile==Profile::Circle?"R":"H",{0,-38});
                const ImVec2 roll = grip({p.x-32,p.y+32},{-1,1});
                scalarPoints[2] = roll;
                draw->AddLine(p,roll,gold,1.5f);
                handle(Part::Roll,roll,depth,{},gold,5);
                draw->AddText({roll.x+8,roll.y-8},gold,"Roll");
            }
            handle(Part::Knot,p,depth,{},focus ? gold : cyan,focus ? 6.f : 4.f);
            if (focus || i==0) draw->AddText({p.x+8,p.y+6},gold,std::to_string(i+1).c_str());
        }
    }
    if (editing) {
        const auto title = query->busy() ? "Finding surface..." : !spline ?
            (draft ? "Click the next point" : "Click the first point") :
            dragging() ? "Esc cancels drag" : "Click to extend   |   Select point or T to move";
        const std::string info = std::string(title)+"   |   "+keys->labelFor(Action::SplineInsert)+
            " split or move   |   "+keys->labelFor(Action::SplineFinish)+" finish";
        const ImVec2 a{origin.x+10,origin.y+size.y-38};
        draw->AddRectFilled(a,{a.x+ImGui::CalcTextSize(info.c_str()).x+20,a.y+28},ink,5);
        draw->AddText({a.x+10,a.y+5},cyan,info.c_str());
    }
    draw->PopClipRect();
}


void SplineEditor::profile(Spline& spline) {
    auto change = undo->trackComponent(scene->selection(),spline,"Edit spline profile");
    bool edited = false;
    auto type = static_cast<int>(spline.profile);
    if (ImGui::Combo("Section", &type, core::kSplineProfileNames, int(Profile::Count))) {
        spline.profile = Profile(type);
        change.commitNow();
        edited = true;
    }
    if (spline.profile==Profile::Custom) {
        const auto& tree = scene->csgTree();
        const auto* source = tree.find(spline.profileUuid);
        const bool valid = source && validSource(tree,source->uuid);
        const auto label = valid ? scene->displayName(source->entity) : "Choose source...";
        if (ImGui::BeginCombo("Slice source",label.c_str())) {
            for (const auto& n : tree.nodes()) {
                if (!validSource(tree,n.uuid)) continue;
                ImGui::PushID(int(entt::to_integral(n.entity)));
                if (ImGui::Selectable(scene->displayName(n.entity).c_str(),n.uuid==spline.profileUuid)) {
                    spline.profileUuid = n.uuid;
                    change.commitNow();
                    edited = true;
                }
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        if (!valid) ImGui::TextWrapped("Choose a primitive or a group without splines. Terrain cannot be a profile.");
        ImGui::TextDisabled("Source local XY plane");
        edited |= ImGui::DragFloat3("Slice origin",&spline.sliceOrigin.x,.02f,0,0,"%.2f m");
        change.track();
        edited |= ImGui::DragFloat3("Slice angles",&spline.sliceRotation.x,.25f,0,0,"%.1f deg");
        change.track();
        ImGui::TextWrapped("Use Profile only under CSG Node on the source to hide its standalone geometry.");
    }
    if (spline.profile==Profile::RoundedRectangle) {
        edited |= ImGui::DragFloat("Corner radius",&spline.cornerRadius,.02f,0,10000,"%.2f m",clamp);
        change.track();
    }
    if (spline.profile==Profile::Trapezoid) {
        edited |= ImGui::SliderFloat("Top ratio",&spline.topRatio,0,1,"%.2f",clamp);
        change.track();
    }
    if (spline.profile==Profile::Ribbon) {
        edited |= ImGui::DragFloat("Thickness",&spline.thickness,.01f,.01f,10000,"%.2f m",clamp);
        change.track();
        ImGui::SetItemTooltip("Nominal thickness at point height 6 m. Use point height to vary it along the path.");
    }
    edited |= ImGui::DragFloat2("Profile scale",&spline.scale.x,.01f,.001f,1000,"%.3f",clamp);
    change.track();
    edited |= ImGui::DragFloat2("Profile offset",&spline.offset.x,.02f,0,0,"%.2f m");
    change.track();
    edited |= ImGui::DragFloat("Profile angle",&spline.rotation,.25f,0,0,"%.1f deg");
    change.track();
    if (edited) scene->markDirty();
}

void SplineEditor::inspector() {
    auto* spline = target();
    if (!spline || !undo || !ImGui::CollapsingHeader("Spline sweep",ImGuiTreeNodeFlags_DefaultOpen)) return;
    if (ImGui::Button(editing ? "Finish editing" : "Edit points")) toggle();
    ImGui::SetItemTooltip("Draw or edit spline    %s",keys->labelFor(Action::SplineEdit));
    ImGui::SameLine();
    ImGui::TextDisabled("%zu points",spline->points.size());
    if (editing) {
        ImGui::TextWrapped("%s toggles selection. Click a point or pink T for the move gizmo. Drag cyan for width, green for height or gold for roll. Esc cancels a drag.",
                           keys->labelFor(Action::SplineTogglePoint));
    }
    if (ImGui::Checkbox("Smooth cubic",&spline->smooth)) {
        auto previous = *spline;
        previous.smooth = !spline->smooth;
        edit(*spline,previous,"Change spline interpolation");
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(spline->points.size()<3);
    if (ImGui::Checkbox("Closed",&spline->closed)) {
        auto previous = *spline;
        previous.closed = !spline->closed;
        edit(*spline,previous,"Toggle closed spline");
    }
    ImGui::SetItemTooltip("Close or open path    %s",keys->labelFor(Action::SplineClose));
    ImGui::EndDisabled();
    if (ImGui::Button("Reverse direction")) reverse(*spline);
    ImGui::SetItemTooltip("Reverse direction    %s",keys->labelFor(Action::SplineReverse));
    ImGui::SeparatorText("Cross-section");
    profile(*spline);
    const auto count = int(spline->points.size());
    if (count < 2) return;

    ImGui::SeparatorText("Control point");
    int point = int(primary()+1);
    if (ImGui::SliderInt("Point",&point,1,count,"%d",clamp)) {
        selection = {uint32_t(point-1)};
        tangentSelected = false;
    }
    ImGui::BeginDisabled(spline->points.size()>=limit);
    if (ImGui::Button("Insert")) {
        const auto span = !spline->closed && point==count ? point-2 : point-1;
        insert(*spline,uint32_t(span),.5f);
    }
    ImGui::SetItemTooltip("Split the adjacent span at its midpoint.");
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(selection.empty() || spline->points.size()-selection.size()<(spline->closed ? 3u:2u));
    if (ImGui::Button("Delete points")) erase(*spline);
    ImGui::SetItemTooltip("Delete selected points    %s",keys->labelFor(Action::SplineDelete));
    ImGui::EndDisabled();
    if (selection.empty()) return;
    if (selection.size()>1) ImGui::TextDisabled("%zu selected. Numeric edits affect point %u.",selection.size(),primary()+1);
    auto& p = spline->points[primary()];
    bool edited = false;
    auto change = undo->trackComponent(scene->selection(),*spline,"Edit spline point");
    edited |= ImGui::DragFloat3("Local position",&p.position.x,.05f,0,0,"%.2f m");
    change.track();
    if (spline->smooth) {
        edited |= ImGui::DragFloat3("Tangent",&p.tangent.x,.05f,0,0,"%.2f");
        change.track();
        ImGui::SetItemTooltip("Cubic derivative. Zero uses the local chord.");
        if (ImGui::Button("Auto tangent")) {
            p.tangent = {};
            change.commitNow();
            edited = true;
        }
    }
    if (spline->profile==Profile::Circle) {
        edited |= ImGui::DragFloat("Radius",&p.radius,.02f,.01f,10000,"%.2f m",clamp);
        change.track();
    } else {
        edited |= ImGui::DragFloat("Width",&p.width,.02f,.01f,10000,"%.2f m",clamp);
        change.track();
        edited |= ImGui::DragFloat("Height",&p.height,.02f,.01f,10000,"%.2f m",clamp);
        change.track();
    }
    edited |= ImGui::DragFloat("Roll",&p.roll,.25f,0,0,"%.1f deg");
    change.track();
    if (edited) scene->markDirty();
}
}
