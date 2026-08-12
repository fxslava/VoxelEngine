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

    // ------------------------------------------------------------------------
    // Stable identity, minted once and then never changed.
    //
    // This is the entity's name in every sense that survives a round trip: the
    // entt handle is a registry index that is reassigned the moment the
    // registry is rebuilt, and the array position in the file is only stable
    // until someone deletes an entity above it. Anything that has to refer to
    // an entity across a deserialisation -- the editor's selection across
    // Play/Stop, most obviously -- has to go through this.
    //
    // See scene/uuid.h for how one is produced and why it is 64 bits.
    // ------------------------------------------------------------------------
    struct UUIDComponent {
        uint64_t value = 0;   // 0 = not yet assigned
    };

    // Display name in the outliner. Not an identity: two entities may share a
    // name without consequence, which is exactly why UUIDComponent above exists
    // separately.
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

    // ------------------------------------------------------------------------
    // MATERIAL ASSET
    //
    // The surface description an artist authors: three texture URIs and the
    // factors that scale them. It is the authored half of the pair, exactly as
    // MeshAssetComponent is to MeshComponent -- a .mat file holds this and
    // nothing else, and the bindless indices the GPU actually samples are
    // resolved from it per frame by core::MaterialLibrary.
    //
    // Which is why this is a POD of strings and floats living in engine_core
    // rather than an object in src/assets/: the serialiser has to write it, the
    // ECS has to store it, and neither may depend on the asset system. The
    // loading, caching and GPU resolution that *do* need AssetManager live one
    // layer up, in src/assets/materialLibrary.h.
    //
    // The three maps are the ones the engine's shared MaterialData contract
    // already carries a slot for and both shaders already sample: base colour,
    // tangent-space normal, and a packed metallic-roughness map (glTF's
    // convention -- roughness in G, metallic in B).
    // ------------------------------------------------------------------------
    struct MaterialAsset {
        std::string albedoUri;
        std::string normalUri;
        std::string roughnessUri;   // packed metallic-roughness

        DirectX::XMFLOAT4 baseColor{ 0.82f, 0.82f, 0.84f, 1.0f };
        DirectX::XMFLOAT3 emissive { 0.0f, 0.0f, 0.0f };

        // Multiplied into whatever roughnessUri supplies, and used on their own
        // when it is empty -- the same way glTF's pbrMetallicRoughness factors
        // work, so an untextured material is still fully describable.
        float roughness = 0.75f;
        float metallic  = 0.0f;
    };

    // ------------------------------------------------------------------------
    // The material an entity is drawn with, held one of two ways.
    //
    //   materialUri non-empty -> the named .mat file is the material, shared by
    //                            every entity that names it. Editing the file
    //                            changes all of them, which is the point.
    //   materialUri empty     -> `inlineMaterial` is the material, owned by this
    //                            entity alone.
    //
    // Two states rather than "a URI plus overrides" because an override set is a
    // question the UI cannot answer honestly: with both populated, no one can
    // tell by looking whether a given field came from the file or the entity.
    // Dropping a texture onto an entity that references a .mat therefore
    // *detaches* it -- the resolved values are copied into inlineMaterial and
    // the URI is cleared -- which is the same move Unity calls instancing a
    // material, and for the same reason: a per-entity edit must not write
    // through to a shared asset.
    // ------------------------------------------------------------------------
    struct MaterialAssetComponent {
        std::string materialUri;
        MaterialAsset inlineMaterial;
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

    // ------------------------------------------------------------------------
    // PROCEDURAL ROCK -- a volumetric modifier, not a mesh.
    //
    // An entity carrying this draws nothing of its own. It edits the voxel
    // density field that the Marching Cubes pass already reads, so the rock ends
    // up made of the same surface as the terrain it sits in, meshed by the same
    // kernel, lit by the same pass. That is the whole reason to spend voxels on
    // a boulder instead of just placing a mesh: a mesh intersects the ground,
    // this merges with it.
    //
    // The entity's core::transform places, orients and stretches it; everything
    // here shapes it. Authored units are metres -- the same units as
    // SvoWorldConfig::worldMin/worldMax -- and deliberately not voxels: a radius
    // in voxels would silently change meaning the moment anyone resized the
    // world or the grid, and nothing in the inspector would show it happening.
    //
    // Kept a POD next to its neighbours here for the reason at the top of this
    // file: sceneSerializer.cpp has to be able to write it field by field, and
    // engine_core may not know that CUDA exists. The GPU-side resolution of
    // these numbers lives in compute/svo/rockModifier.h.
    // ------------------------------------------------------------------------
    struct VoxelRockComponent {
        /// Base sphere radius in metres, before core::transform::scale is
        /// applied. A non-uniform scale turns the base sphere into an ellipsoid.
        float radius = 4.0f;

        /// Ridged-noise displacement, as a fraction of `radius`. This is what
        /// makes the rock a rock and not a ball -- and it is also why the
        /// modifier reaches further than `radius`, which is the trap that
        /// rockWorldBounds() exists to avoid.
        float ridgeAmplitude = 0.35f;

        /// Ridge frequency in cycles per metre of *local* space, so the surface
        /// detail keeps its size as the rock is scaled up rather than smearing.
        float noiseFrequency = 0.35f;

        /// Domain warp distance in metres. Bends the field before the ridges are
        /// sampled, which is what turns onion-like concentric ridges into the
        /// folded, faulted look of real rock.
        float warpStrength = 0.4f;

        /// Ridge octaves; each doubles the frequency and halves the amplitude.
        uint32_t octaves = 4;

        /// Decorrelates one rock from the next. Two rocks with identical
        /// parameters and different seeds are different rocks.
        uint32_t seed = 1337;

        /// Smooth-union radius in metres, blending the rock into whatever
        /// surface it meets. 0 is a hard union, which leaves a visible crease
        /// where the two surfaces cross.
        float blendRadius = 0.0f;
    };

    // ------------------------------------------------------------------------
    // AUTHORING RANGE FOR VoxelRockComponent
    //
    // Declared beside the component rather than inside whichever panel happens
    // to draw it, because there are two of those -- the editor's Details panel
    // and the game's debug overlay -- and a range that lived in one of them
    // would be a range the other disagreed with.
    //
    // These are real limits, not slider cosmetics. rockWorldBounds() derives the
    // affected chunk box from radius, ridgeAmplitude and warpStrength together,
    // so a radius outside this range does not merely look wrong: it asks
    // RockModifierSystem to rewrite a volume the page pool cannot hold, and the
    // dispatch is refused with nothing on screen to explain why. Both inspectors
    // clamp to these, which is what keeps a typed value as safe as a dragged one.
    //
    // Units are metres, matching the component's own documentation and
    // SvoWorldConfig::worldMin/worldMax.
    // ------------------------------------------------------------------------

    /// A quarter-metre pebble to a hundred-metre outcrop. The upper bound is a
    /// twentieth of the default world's 2 km span, which is about the largest
    /// single feature that still makes sense as one modifier rather than terrain.
    inline constexpr float kRockRadiusMin = 0.25f;
    inline constexpr float kRockRadiusMax = 100.0f;

    /// Displacement as a fraction of the radius. Past 1 the ridges reach further
    /// than the sphere they modulate and the surface self-intersects.
    inline constexpr float kRockRidgeMin = 0.0f;
    inline constexpr float kRockRidgeMax = 1.0f;

    /// Cycles per metre of local space. Below the minimum the noise is flat over
    /// the whole rock; above the maximum it aliases against the voxel grid.
    inline constexpr float kRockFrequencyMin = 0.01f;
    inline constexpr float kRockFrequencyMax = 3.0f;

    /// Domain warp distance in metres, and a direct addend to the modifier's
    /// reach -- hence a bound well below the radius maximum.
    inline constexpr float kRockWarpMin = 0.0f;
    inline constexpr float kRockWarpMax = 10.0f;

    /// Each octave doubles the frequency and halves the amplitude, so past eight
    /// the contribution is below the density field's quantisation step.
    inline constexpr int kRockOctavesMin = 1;
    inline constexpr int kRockOctavesMax = 8;

    /// Smooth-union distance in metres into the surface underneath.
    inline constexpr float kRockBlendMin = 0.0f;
    inline constexpr float kRockBlendMax = 8.0f;
}
