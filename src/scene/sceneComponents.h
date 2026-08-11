#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <string>

// ============================================================================
// AUTHORED SCENE DATA
//
// Everything in this header describes what an entity *is*, in terms that
// survive a round trip through a .scene file. That is the line it draws against
// scene/components.h next door, which describes what the GPU is currently
// holding for that entity: MeshComponent carries bindless indices and D3D12
// buffer views, and those are addresses in this process, meaningless tomorrow.
//
// So the two coexist on the same entity and neither is redundant:
//
//     MeshAssetComponent   "this is the damaged helmet"     -> serialised
//     MeshComponent        "...and here is its vertex SRV"  -> rebuilt on load
//
// The editor's asset resolution step is what turns the first into the second,
// asynchronously, exactly as the runtime scene does for its own pop-ins.
//
// Consequently nothing here may hold a pointer, a handle or a GPU type. These
// are PODs of strings and floats on purpose -- sceneSerializer.cpp is the only
// place that needs to know how to write them, and it can do so field by field.
// ============================================================================

namespace core {

    // Display name in the outliner. Not an identity: entities are identified by
    // their entt handle at runtime and by array position in the file, so two
    // entities may share a name without consequence.
    struct NameComponent {
        std::string name;
    };

    // ------------------------------------------------------------------------
    // What to draw, by URI rather than by resource.
    //
    // The URIs are AssetManager's own vocabulary ("file://assets/x.gltf",
    // "sys://meshes/cube"), so loading a scene is a matter of handing each
    // string back to the manager that produced it.
    //
    // Material parameters ride along here rather than in a separate component
    // because the editor authors exactly these four values and MaterialComponent
    // -- which is reflection-driven and keyed by shader property hashes -- cannot
    // be written to a file without also writing the shader layout it was built
    // against.
    // ------------------------------------------------------------------------
    struct MeshAssetComponent {
        std::string meshUri;
        std::string albedoUri;   // empty = untextured, shaded by baseColor alone

        DirectX::XMFLOAT4 baseColor{ 0.82f, 0.82f, 0.84f, 1.0f };
        float roughness = 0.75f;
        float metallic  = 0.0f;
    };

    // Shapes the editor can author. A parallel enum to physics::ShapeKind rather
    // than a reuse of it, and deliberately so: engine_core sits *below*
    // engine_physics and must not include its headers (see ProjectSources.cmake).
    // The editor maps between the two at the one point where it builds a body.
    enum class ColliderShape : uint8_t {
        Box     = 0,
        Sphere  = 1,
        Capsule = 2
    };

    // ------------------------------------------------------------------------
    // Authored rigid body. Instantiated into Jolt when the editor enters Play
    // and destroyed when it leaves, which is why this holds a description and
    // never a BodyHandle -- the handle is a property of a simulation run, not of
    // the scene.
    //
    // autoFitCollider asks the editor to derive halfExtents/radius from the
    // mesh's AABB at the moment the body is created, so dropping an asset in and
    // pressing Play does something sensible before anyone opens the inspector.
    // ------------------------------------------------------------------------
    struct RigidBodyComponent {
        ColliderShape shape = ColliderShape::Box;
        bool isStatic = false;
        bool autoFitCollider = true;

        DirectX::XMFLOAT3 halfExtents{ 0.5f, 0.5f, 0.5f };   // Box
        float radius     = 0.5f;                              // Sphere, Capsule
        float halfHeight = 0.5f;                              // Capsule

        /// Kilograms. Zero or less lets Jolt derive it from the shape's volume.
        float mass = 0.0f;

        float friction    = 0.4f;
        float restitution = 0.15f;
        float gravityFactor = 1.0f;
    };
}
