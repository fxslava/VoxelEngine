#include "editor/commands/editorUndo.h"

#include "core/logger.h"
#include "compute/svo/csgTree.h"
#include <unordered_map>
#include "editor/editorScene.h"

namespace editor {
    CommandContext EditorUndo::context() {
        CommandContext ctx;
        ctx.scene = scene;
        return ctx;
    }

    uint64_t EditorUndo::uuidOf(entt::entity entity) const {
        return scene ? scene->uuidOf(entity) : 0;
    }

    void EditorUndo::selectTarget(uint64_t uuid) {
        if (!scene || uuid == 0) return;

        const entt::entity target = scene->findByUUID(uuid);
        if (target != entt::null) {
            scene->select(target);
            return;
        }

        if (!scene->hasSelection()) scene->clearSelection();
    }

    bool EditorUndo::undo() {
        pending.reset();
        pendingKey = 0;

        const uint64_t target = history.undoTarget();

        CommandContext ctx = context();
        if (!history.undo(ctx)) return false;

        selectTarget(target);
        return true;
    }

    bool EditorUndo::redo() {
        pending.reset();
        pendingKey = 0;

        const uint64_t target = history.redoTarget();

        CommandContext ctx = context();
        if (!history.redo(ctx)) return false;

        selectTarget(target);
        return true;
    }

    void EditorUndo::recordStep(std::unique_ptr<IEditorCommand> command, bool merge) {
        if (!command) return;
        if (grouping) stepsInGroup.push_back(std::move(command));
        else history.push(std::move(command), merge);
    }

    void EditorUndo::beginGroup() {
        if (grouping || pending) throw std::logic_error("Finish the current editor gesture first");
        grouping = true;
    }

    bool EditorUndo::finishGroup(const std::string& label, bool commit) {
        if (!grouping) return false;
        grouping = false;
        if (stepsInGroup.empty()) return true;
        const auto target = stepsInGroup.front()->targetUuid();
        auto command = std::make_unique<CsgCompositeCommand>(label.c_str(), target, std::move(stepsInGroup));
        stepsInGroup.clear();
        if (commit) {
            history.push(std::move(command));
            return true;
        }
        auto ctx = context();
        return command->revert(ctx);
    }

    void EditorUndo::clear() {
        grouping = false;
        stepsInGroup.clear();
        pending.reset();
        pendingKey = 0;
        history.clear();
    }

    void EditorUndo::recordCreate(entt::entity entity, const char* label) {
        if (!scene) return;

        if (auto command = EntityLifetimeCommand::capture(
                label, EntityLifetimeCommand::Sense::Create, *scene, entity)) {
            recordStep(std::move(command),  false);
        }
    }

    void EditorUndo::recordDestroyTree(entt::entity entity, const char* label) {
        if (!scene) return;

        scene->refreshCsgTree();
        const EditorScene::CsgDeletion plan = scene->planCsgDeletion(entity);
        if (plan.entities.empty()) return;
        for (auto e:plan.entities) if (scene->locked(e)) return;

        const uint64_t primary = scene->uuidOf(entity);

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.reserve(plan.entities.size() + 1);

        for (const entt::entity member : plan.entities) {
            if (auto step = EntityLifetimeCommand::capture(
                    label, EntityLifetimeCommand::Sense::Destroy, *scene, member)) {
                steps.push_back(std::move(step));
            }
        }

        if (plan.slotHolder != entt::null) {
            const uint64_t holderUuid = scene->uuidOf(plan.slotHolder);
            entt::registry& world = scene->registry();

            const auto* opBefore    = world.try_get<core::VoxelOperatorComponent>(plan.slotHolder);
            const auto* layerBefore = world.try_get<core::ProceduralLayerComponent>(plan.slotHolder);

            const core::VoxelOperatorComponent   opWas    = opBefore    ? *opBefore    : core::VoxelOperatorComponent{};
            const core::ProceduralLayerComponent layerWas = layerBefore ? *layerBefore : core::ProceduralLayerComponent{};

            scene->clearCsgSlotsNaming(plan.slotHolder, plan.entities);

            if (holderUuid != 0 && opBefore) {
                steps.push_back(std::make_unique<ComponentValueCommand<core::VoxelOperatorComponent>>(
                    label, holderUuid, opWas,
                    world.get<core::VoxelOperatorComponent>(plan.slotHolder)));
            }
            if (holderUuid != 0 && layerBefore) {
                steps.push_back(std::make_unique<ComponentValueCommand<core::ProceduralLayerComponent>>(
                    label, holderUuid, layerWas,
                    world.get<core::ProceduralLayerComponent>(plan.slotHolder)));
            }
        }

        for (const entt::entity member : plan.entities) scene->destroyEntity(member);

        if (steps.empty()) return;

        recordStep(std::make_unique<CsgCompositeCommand>(label, primary, std::move(steps)),
                      false);
    }

    namespace {
        using Steps=std::vector<std::unique_ptr<IEditorCommand>>;
        template<class T>
        void assign(EditorScene& scene, Steps& steps, entt::entity e, T next, const char* label) {
            auto& current=scene.registry().get<T>(e);
            steps.push_back(std::make_unique<ComponentValueCommand<T>>(label,scene.uuidOf(e),current,next));
            current=next;
        }

        // A group never consumes an operand slot. Prepare the replacement
        // transform before touching the document, including the shear test.
        bool moveToGroup(EditorScene& scene, uint64_t id, uint64_t parent, Steps& steps) {
            using namespace DirectX;
            const auto& tree=scene.csgTree();
            const auto* node=tree.find(id);
            if (!node || node->isLayer || !tree.canParent(id,parent) || scene.locked(node->entity) ||
                (parent && (!tree.find(parent)->isGroup || scene.locked(tree.find(parent)->entity))) ||
                (node->parent && !tree.find(node->parent)->isGroup)) return false;
            const auto* source=tree.globalTransform(id);
            const auto* dest=tree.globalTransform(parent);
            if (!source || source->singular || (dest && dest->singular)) return false;
            const auto desired=compute::svo::affineToMatrix(source->objectToWorld) *
                (dest ? compute::svo::affineToMatrix(dest->worldToObject) : XMMatrixIdentity());
            XMVECTOR scale,rotation,translation;
            core::transform local;
            if (!XMMatrixDecompose(&scale,&rotation,&translation,desired)) return false;
            XMStoreFloat3(&local.position,translation);
            XMStoreFloat3(&local.scale,scale);
            local.setRotationFromQuaternion(rotation);
            local.currentMatrix=local.previousMatrix=local.getMatrix();
            for (int i=0;i<4;i++) if (!XMVector4NearEqual(local.currentMatrix.r[i],desired.r[i],
                    XMVectorReplicate(.0005f))) return false;
            if (node->isOperator && (std::abs(local.scale.x-local.scale.y)>.0001f ||
                                     std::abs(local.scale.x-local.scale.z)>.0001f)) return false;
            auto& r=scene.registry();
            if (!r.all_of<core::transform>(node->entity)) return false;
            auto c=r.get<core::VoxelNodeComponent>(node->entity);
            c.parentGroup=parent;
            assign(scene,steps,node->entity,c,"Change group");
            assign(scene,steps,node->entity,local,"Preserve world transform");
            return true;
        }
    }

    entt::entity EditorUndo::groupSelection(const std::string& name) {
        if (!scene || !scene->canAddNodes(1,false)) return entt::null;
        scene->refreshCsgTree();
        auto& tree=scene->csgTree();
        std::vector<uint64_t> ids;
        compute::svo::WorldBounds bounds;
        for (auto id:scene->selectedIds()) {
            auto* n=tree.find(id);
            if (!n || n->isLayer) continue;
            const auto* p=tree.find(n->parent);
            if (p && p->isProceduralLayer) n=p;
            if (n->parent && !tree.find(n->parent)->isGroup) return entt::null;
            bool skip=false;
            for (auto a=tree.find(n->parent);a;a=tree.find(a->parent)) skip|=scene->isSelected(a->entity);
            if (skip || std::find(ids.begin(),ids.end(),n->uuid)!=ids.end()) continue;
            if (scene->locked(n->entity) || tree.subtreeHeight(n->uuid)+1>=core::kMaxCsgDepth) return entt::null;
            ids.push_back(n->uuid);
            bounds=compute::svo::boundsHull(bounds,tree.solidBounds(n->uuid));
        }
        if (ids.empty() || bounds.isEmpty()) return entt::null;
        auto group=scene->createEmpty(name,{(bounds.min.x+bounds.max.x)*.5f,
            (bounds.min.y+bounds.max.y)*.5f,(bounds.min.z+bounds.max.z)*.5f});
        scene->registry().emplace<core::VoxelNodeComponent>(group).group=true;
        const auto parent=scene->uuidOf(group);
        scene->refreshCsgTree();
        Steps steps;
        steps.push_back(EntityLifetimeCommand::capture("Group",EntityLifetimeCommand::Sense::Create,*scene,group));
        for (auto id:ids) if (!moveToGroup(*scene,id,parent,steps)) {
            auto ctx=context();
            for (auto it=steps.rbegin();it!=steps.rend();++it) (*it)->revert(ctx);
            return entt::null;
        }
        recordStep(std::make_unique<CsgCompositeCommand>("Group selection",parent,std::move(steps)));
        scene->select(group);
        scene->markDirty();
        return group;
    }

    entt::entity EditorUndo::duplicateTree(entt::entity root) {
        if (!scene || scene->locked(root)) return entt::null;
        auto plan=scene->planCsgDeletion(root);
        if (plan.entities.empty() || !scene->canAddNodes(unsigned(plan.entities.size()),false)) return entt::null;
        std::unordered_map<uint64_t,uint64_t> remap;
        auto& r=scene->registry();
        Steps steps;
        const auto mapped=[&](uint64_t id){return remap.count(id) ? remap.at(id) : id;};
        std::vector<entt::entity> copies;
        for (auto original:plan.entities) {
            const auto e=scene->duplicate(original);
            if (e==entt::null) {
                for (auto c:copies) scene->destroyEntity(c);
                return entt::null;
            }
            copies.push_back(e);
            remap[scene->uuidOf(original)]=scene->uuidOf(e);
        }
        for (size_t i=0;i<copies.size();++i) {
            const auto e=copies[i],old=plan.entities[i];
            auto& node=r.get<core::VoxelNodeComponent>(e);
            node.parentGroup=mapped(node.parentGroup);
            if (auto* spline=r.try_get<core::VoxelSplineComponent>(e))
                spline->profileUuid=mapped(spline->profileUuid);
            if (auto* op=r.try_get<core::VoxelOperatorComponent>(e)) {
                const auto& original=r.get<core::VoxelOperatorComponent>(old);
                op->operandA=mapped(original.operandA);
                op->operandB=mapped(original.operandB);
            }
            if (auto* l=r.try_get<core::ProceduralLayerComponent>(e))
                l->content=mapped(r.get<core::ProceduralLayerComponent>(old).content);
            steps.push_back(EntityLifetimeCommand::capture("Duplicate",EntityLifetimeCommand::Sense::Create,*scene,e));
        }
        const auto id=mapped(scene->uuidOf(root));
        recordStep(std::make_unique<CsgCompositeCommand>("Duplicate hierarchy",id,std::move(steps)));
        scene->select(scene->findByUUID(id));
        return scene->selection();
    }

    bool EditorUndo::reparentCsgNode(uint64_t node, uint64_t newParent, int newSlot) {
        if (!scene) return false;

        scene->refreshCsgTree();
        const auto& tree=scene->csgTree();
        const auto* src=tree.find(node);
        const auto* dst=tree.find(newParent);
        if (!src || !tree.canParent(node,newParent) || scene->locked(src->entity)
            || (dst && scene->locked(dst->entity))) return false;
        const auto* old=tree.find(src->parent);
        if ((dst && dst->isGroup) || (old && old->isGroup)) {
            Steps steps;
            if (!moveToGroup(*scene,node,newParent,steps)) {
                scene->setDiagnostic("Cannot preserve this transform. Detach first or use uniform group scale.");
                return false;
            }
            recordStep(std::make_unique<CsgCompositeCommand>("Change group",node,std::move(steps)));
            scene->markDirty();
            return true;
        }
        auto command = ReparentCsgNodeCommand::capture(*scene, node, newParent, newSlot);
        if (!command) return false;

        recordStep(std::move(command),  false);
        return true;
    }

    void EditorUndo::recordCreateInSlot(entt::entity created, uint64_t parent, int slot,
                                        const char* label) {
        if (!scene) return;

        const uint64_t uuid = scene->uuidOf(created);

        auto lifetime = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, created);

        // A new child starts at the operator's origin. Only moving an existing
        // node should compensate its transform to keep it fixed in the world.
        auto reparent = ReparentCsgNodeCommand::capture(
            *scene, uuid, parent, slot, ReparentCsgNodeCommand::Placement::KeepLocal);

        if (!reparent) {
            if (lifetime) recordStep(std::move(lifetime),  false);
            return;
        }
        if (!lifetime) {
            recordStep(std::move(reparent),  false);
            return;
        }

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(lifetime));
        steps.push_back(std::move(reparent));

        recordStep(std::make_unique<CsgCompositeCommand>(label, uuid, std::move(steps)),
                      false);
    }

    void EditorUndo::recordCreateWrapped(entt::entity node, entt::entity layer,
                                         const char* label) {
        if (!scene) return;

        auto layerStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, layer);
        auto nodeStep = EntityLifetimeCommand::capture(
            label, EntityLifetimeCommand::Sense::Create, *scene, node);

        if (!layerStep || !nodeStep) {
            if (layerStep) recordStep(std::move(layerStep),  false);
            if (nodeStep)  recordStep(std::move(nodeStep),   false);
            return;
        }

        std::vector<std::unique_ptr<IEditorCommand>> steps;
        steps.push_back(std::move(layerStep));
        steps.push_back(std::move(nodeStep));

        recordStep(std::make_unique<CsgCompositeCommand>(label, scene->uuidOf(node),
                                                           std::move(steps)),
                      false);
    }

    void EditorUndo::beginInteraction(uint64_t key, std::unique_ptr<IEditorCommand> command) {
        if (pending && pendingKey != key) {
            pending.reset();
        }

        pending = std::move(command);
        pendingKey = key;
    }

    void EditorUndo::cancelInteraction(uint64_t key) {
        if (!isInteracting(key)) return;
        auto ctx=context();
        pending->revert(ctx);
        pending.reset();
        pendingKey=0;
    }

    void EditorUndo::endInteraction(uint64_t key) {
        if (!pending || pendingKey != key) return;

        CommandContext ctx = context();

        if (!pending->captureResult(ctx)) {
            LOG_WARN("[Editor] Dropping the '{}' edit: its target went away mid-gesture.",
                     pending->name());
            pending.reset();
            pendingKey = 0;
            return;
        }

        recordStep(std::move(pending),  true);
        pendingKey = 0;
    }
}
