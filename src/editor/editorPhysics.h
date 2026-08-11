#pragma once
#include "physics/physicsEngine.h"

#include <entt/entt.hpp>
#include <unordered_map>

namespace editor {

    class EditorScene;

    // ==========================================================================
    // PLAY MODE PHYSICS
    //
    // Owns the PhysicsEngine and the mapping from entities to Jolt bodies, for
    // the duration of one Play session.
    //
    // Bodies exist only while playing. That is the central decision here, and it
    // is what makes Stop exact: nothing accumulated during a session survives it,
    // so restoring the scene is a matter of dropping every body and reloading the
    // snapshot EditorScene took on the way in. The alternative -- keeping bodies
    // alive in Edit mode and merely not stepping them -- means every gizmo drag
    // has to be mirrored into Jolt, every component edit has to rebuild a shape,
    // and a missed one leaves the simulation quietly disagreeing with the scene.
    //
    // Physics is *not* stepped in Edit mode at all, which is stronger than
    // stepping with dt = 0: Jolt still resolves contacts and puts bodies to sleep
    // on a zero step, and a paused editor should be doing nothing.
    // ==========================================================================
    class EditorPhysics {
    public:
        bool initialize();
        void shutdown();

        bool isInitialized() const { return engine.isInitialized(); }

        /// Instantiates a body for every entity carrying a RigidBodyComponent.
        /// Returns the number created. Safe to call with no such entities -- the
        /// ground plane is still there, and Play simply has nothing to simulate.
        uint32_t beginPlay(EditorScene& scene);

        /// Destroys every body created by beginPlay(). The caller restores the
        /// scene's transforms; this only releases the simulation.
        void endPlay();

        /// Advances by whole fixed steps and writes the results back onto the
        /// entities' transforms.
        void step(float frameDeltaTime, EditorScene& scene);

        physics::PhysicsEngine& physicsEngine() { return engine; }

        uint32_t liveBodyCount() const { return static_cast<uint32_t>(bodies.size()); }

    private:
        // ----------------------------------------------------------------------
        // One entity's live body, plus the offset that reconciles the two origins.
        //
        // Jolt's shapes are centred on the body; a mesh's AABB usually is not
        // centred on the entity's pivot. localCentre is that difference, in the
        // entity's local space and already scaled, so it is a constant for the
        // session and does not have to be re-derived from the mesh every frame.
        // It is rotated into world space on the way in and back out, which is
        // what keeps a rotating body's pivot in the right place.
        // ----------------------------------------------------------------------
        struct BodyBinding {
            physics::BodyHandle body;
            DirectX::XMFLOAT3   localCentre{ 0.0f, 0.0f, 0.0f };
        };

        /// Builds a BodyDesc from the entity's authored components, deriving the
        /// collider from the mesh AABB when the component asks for it.
        bool describeBody(const EditorScene& scene,
                          entt::entity entity,
                          physics::BodyDesc& outDesc,
                          DirectX::XMFLOAT3& outLocalCentre) const;

        physics::PhysicsEngine engine;

        std::unordered_map<entt::entity, BodyBinding> bodies;

        /// Leftover simulation time between frames. Reset on beginPlay() so a
        /// long pause before pressing Play is not paid off as a burst of steps.
        float accumulator = 0.0f;
    };
}
