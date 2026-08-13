#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <iterator>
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
    // WHICH CHANNEL OF A MAP A SCALAR COMES FROM
    //
    // A greyscale material input -- roughness, metallic -- is almost never
    // authored as its own texture. It arrives packed into one channel of a
    // shared map: glTF puts roughness in G and metallic in B of a single
    // metallic-roughness image, Unreal's ORM convention adds occlusion in R, and
    // plenty of assets in the wild pack them the other way round. Without a
    // selector the engine has to guess one convention and mis-shade everything
    // authored against another, which is exactly the bug this enum closes.
    //
    // The numbering is the channel index and is a GPU contract: it is uploaded
    // verbatim in renderer::MaterialData and turned into a mask by
    // SelectChannel() in src/shaders/common.hlsli. Do not renumber it.
    //
    // R is the default rather than glTF's G/B because a zeroed material has to
    // mean something: the reflected MaterialComponent path fills its constant
    // buffer with zeroes, so any other default would have the authored materials
    // and the reflected ones disagree about an unset field. Materials that carry
    // a packed glTF map therefore say so explicitly -- see the importer in
    // assets/gltfMaterialImport.h, which sets G/B on the way in.
    // ------------------------------------------------------------------------
    enum class TextureChannel : uint32_t {
        R = 0,
        G = 1,
        B = 2,
        A = 3,

        Count
    };

    // Labels for the inspector's channel combos, indexed by the enum -- the same
    // arrangement kViewportRenderModeNames uses, and for the same reason: a
    // channel added without a name here fails the static_assert instead of
    // showing an empty row.
    inline constexpr const char* kTextureChannelNames[] = { "R", "G", "B", "A" };
    static_assert(std::size(kTextureChannelNames) == static_cast<size_t>(TextureChannel::Count),
                  "kTextureChannelNames is out of step with TextureChannel");

    /// Clamps an authored or hand-edited index into the enum. A .scene or .mat
    /// file is user-editable text, so a 7 has to land somewhere defined rather
    /// than reach the shader as a mask that selects nothing.
    inline constexpr TextureChannel toTextureChannel(uint32_t index) {
        return (index < static_cast<uint32_t>(TextureChannel::Count))
             ? static_cast<TextureChannel>(index)
             : TextureChannel::R;
    }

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
    // tangent-space normal, and a packed scalar map that feeds both roughness
    // and metallic.
    //
    // That third map is one texture rather than two on purpose, and the channel
    // selectors below are what make it general: glTF ships roughness and
    // metallic packed into one image, so a material that named them separately
    // would bind the same texture twice and sample it twice for no gain. Routing
    // is per-scalar, so the same map can serve G to roughness and B to metallic
    // -- or R to both, for an asset that really does carry one greyscale mask.
    // ------------------------------------------------------------------------
    struct MaterialAsset {
        std::string albedoUri;
        std::string normalUri;
        std::string roughnessUri;   // packed scalar map: see the channels below

        DirectX::XMFLOAT4 baseColor{ 0.82f, 0.82f, 0.84f, 1.0f };
        DirectX::XMFLOAT3 emissive { 0.0f, 0.0f, 0.0f };

        // Multiplied into whatever roughnessUri supplies, and used on their own
        // when it is empty -- the same way glTF's pbrMetallicRoughness factors
        // work, so an untextured material is still fully describable.
        float roughness = 0.75f;
        float metallic  = 0.0f;

        // Which channel of roughnessUri each of the two scalars above is
        // multiplied by. Ignored entirely when the map is absent, so an
        // untextured material is unaffected by them.
        TextureChannel roughnessChannel = TextureChannel::R;
        TextureChannel metallicChannel  = TextureChannel::R;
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

    // ------------------------------------------------------------------------
    // ANALYTIC SPHERE -- the pipeline's ground truth.
    //
    // Same class of object as VoxelRockComponent above: a volumetric modifier
    // that edits the density field rather than drawing anything itself. The
    // difference is the whole point of it -- there is no noise, no domain warp
    // and no fractal, so the surface it asks for is known in closed form at
    // every point in space.
    //
    // That is what makes it a debugging instrument. When a rock shows a seam at
    // a chunk plane or a facet in its normals, there is no way to tell a meshing
    // bug from noise that genuinely does that; the reference surface is not
    // known independently of the code under test. A sphere of radius r about c
    // is exactly |p - c| - r, so every artefact on it -- a seam, a terrace, a
    // pinched normal, a chunk that meshed one voxel out of step -- is a defect
    // in the SVO, the quantisation or the mesher, and can be measured against
    // the analytic answer rather than eyeballed.
    //
    // Consequently: do not add noise, jitter or displacement to this component.
    // Its value is precisely that it has none.
    //
    // centreOffset is in LOCAL metres, applied before the entity's transform, so
    // the sphere can be pushed off the origin of its own space to sit a surface
    // deliberately across a chunk boundary -- which is the seam case one wants
    // to put under a microscope. Moving the entity moves the whole local frame
    // and would carry the boundary along with it, so the offset has to be a
    // separate authored field rather than just "use the transform".
    // ------------------------------------------------------------------------
    struct VoxelSphereComponent {
        /// Radius in metres, before core::transform::scale. A non-uniform scale
        /// turns it into an ellipsoid -- still analytic, and still a useful test,
        /// but the exact-distance property below only holds under uniform scale.
        float radius = 10.0f;

        /// Centre in local metres, applied before the transform. Non-zero pushes
        /// the surface off the entity's own origin.
        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };

        /// Smooth-union distance in metres into the surface underneath. Defaults
        /// to a hard union, unlike the rock: a blend is a second thing that can
        /// bend the surface, and the reference shape should be the sphere the
        /// user asked for until they ask otherwise.
        float blendRadius = 0.0f;
    };

    // ------------------------------------------------------------------------
    // AUTHORING RANGE FOR VoxelSphereComponent
    //
    // Same contract as the rock's, for the same reason -- see the block above
    // kRockRadiusMin. The reach here is just `radius` (plus scale), with no
    // noise term inflating it, so the radius bound alone decides how many chunks
    // an edit rewrites.
    // ------------------------------------------------------------------------

    /// Sub-voxel to a hundred metres. The minimum is deliberately far below the
    /// rock's: a sphere smaller than a voxel is a legitimate test -- it is how
    /// one checks what the mesher does with a feature it cannot resolve.
    inline constexpr float kSphereRadiusMin = 0.05f;
    inline constexpr float kSphereRadiusMax = 100.0f;

    /// Local-space centre offset, metres. Bounded like a radius because it moves
    /// the field the same way and enters the same chunk-selection box.
    inline constexpr float kSphereOffsetLimit = 100.0f;

    /// Smooth-union distance in metres into the surface underneath.
    inline constexpr float kSphereBlendMin = 0.0f;
    inline constexpr float kSphereBlendMax = 8.0f;

    // ------------------------------------------------------------------------
    // HOW THE VOXEL SURFACE IS BUILT AND DRAWN.
    //
    // The two are ONE choice, not two, and that is the whole reason this is a
    // single enum rather than a pair of bools. The mode gates EXTRACTION as well
    // as drawing: whichever representation is off is never built, so there is
    // nothing of it in any buffer to be drawn by mistake. Two independent flags
    // would permit "extract cubes, draw mesh", which draws nothing, and "extract
    // both, draw both", which z-fights along every face.
    //
    // The numbering is written into the .scene file. Do not renumber it; append.
    // ------------------------------------------------------------------------
    enum class VoxelRenderMode : uint32_t {
        /// Discrete shell voxels, one instanced cube per surface voxel, drawn
        /// indirectly per LOD cascade. What the raw density field actually
        /// contains, with no interpolation -- so it is also the mode to read
        /// when the question is "what is in the pool" rather than "how does it
        /// look".
        Cubes = 0,

        /// Marching Cubes surface, LOD-banded and VRAM-budgeted.
        SmoothMesh = 1,

        Count
    };

    inline constexpr const char* kVoxelRenderModeNames[] = { "Cubes", "Smooth Mesh" };
    static_assert(std::size(kVoxelRenderModeNames) == static_cast<size_t>(VoxelRenderMode::Count),
                  "kVoxelRenderModeNames is out of step with VoxelRenderMode");

    /// Clamps an authored or hand-edited index into the enum, exactly as
    /// toTextureChannel() does and for the same reason: a .scene file is
    /// user-editable text and a 7 has to land somewhere defined.
    inline constexpr VoxelRenderMode toVoxelRenderMode(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelRenderMode::Count))
             ? static_cast<VoxelRenderMode>(index)
             : VoxelRenderMode::Cubes;
    }

    // ------------------------------------------------------------------------
    // GLOBAL VOXEL SETTINGS -- the world every modifier above is written into.
    //
    // Scene-level rather than per-entity: there is exactly one voxel grid, and
    // every VoxelRockComponent/VoxelSphereComponent in the document addresses it
    // in world metres. It is stored in the registry's context (entt ctx()) and
    // written into the .scene file alongside the entity array, so a scene that
    // authored a 2 km world does not silently open onto a 500 m one.
    //
    // WHY THE TERRAIN IS A FIELD HERE AND NOT A CONSTANT
    //
    // It used to be neither -- the editor hardcoded one heightmap URI and
    // voxelised it on every startup, so a "new scene" was never empty and there
    // was no way to author one that was. An empty `heightmapUri` is now the
    // default and means exactly what it says: a pristine, all-air world. See
    // EditorVoxelWorld::updateTerrain().
    //
    // WHAT IS NOT HERE
    //
    // Page dimension (32) and LOD count (3) are compile-time contracts shared
    // with the kernels -- SVO_PAGE_DIM and SVO_MAX_LODS are baked into the PTX
    // for voxelize, rock, sphere, mc, render and svo. Exposing them as authored
    // numbers would let a scene ask for a world the kernels cannot address. The
    // inspector shows them read-only, derived from the compute layer.
    // ------------------------------------------------------------------------
    struct GlobalVoxelSettings {
        /// World-space extent of the whole grid, in metres.
        DirectX::XMFLOAT3 worldMin{ -1000.0f,  -50.0f, -1000.0f };
        DirectX::XMFLOAT3 worldMax{  1000.0f,  250.0f,  1000.0f };

        /// Macro-chunks along each axis. Each is SVO_PAGE_DIM (32) voxels, so
        /// the LOD0 voxel resolution is gridN * 32 and the voxel size falls out
        /// of that against the extent above.
        uint32_t gridX = 128;
        uint32_t gridY = 20;
        uint32_t gridZ = 128;

        /// Base terrain to voxelise on load. EMPTY IS THE DEFAULT AND MEANS AN
        /// EMPTY WORLD -- nothing is generated, and the modifiers' restore
        /// target is air rather than a heightmap surface.
        std::string heightmapUri;
        uint32_t heightmapWidth  = 4097;
        uint32_t heightmapHeight = 4097;

        /// Metres of world height the heightmap's full 0..1 range maps onto,
        /// measured up from worldMin.y. Deliberately independent of worldMax.y:
        /// the space above it is headroom to build in, and stretching the
        /// terrain to fill the grid ceiling is not the same thing.
        float terrainHeightMetres = 300.0f;

        /// Which surface representation is extracted and drawn. Authored rather
        /// than a debug console variable because it is a property of how the
        /// scene is meant to look, not of one session's diagnostics.
        VoxelRenderMode renderMode = VoxelRenderMode::Cubes;

        // --- Streaming --------------------------------------------------------
        //
        // How much of the world has memory behind it at once. The page pool is
        // finite and the world is not: at the defaults the grid is 327,680
        // macro-chunks and the pool holds 32,768 pages, so something has to
        // choose which tenth is real. This is that choice, expressed as a
        // distance from the camera.

        /// Chunks within this many metres of the camera are made resident.
        float streamingRadius = 512.0f;

        /// Extra distance a chunk must drift before it is evicted, on top of
        /// streamingRadius. Hysteresis, and not optional: with a single radius a
        /// camera hovering on the boundary loads and evicts the same chunk on
        /// alternate frames, which is the most expensive thing streaming can do.
        float streamingEvictMargin = 128.0f;

        /// False pins everything a placement covers, ignoring distance. Correct
        /// for a scene small enough to fit in the pool, and the honest way to
        /// take streaming out of the picture when diagnosing something else.
        bool streamingEnabled = true;
    };

    // --- Authoring range for GlobalVoxelSettings -----------------------------
    //
    // Real limits, like the rock's. The page pool is sized maxPages * 32^3
    // bytes at LOD0 alone, and the page table is gridX*gridY*gridZ uint32 --
    // so a grid typed past these does not merely look wrong, it fails to
    // allocate at a point where the only symptom is a world that never appears.

    inline constexpr uint32_t kVoxelGridMin = 1;
    inline constexpr uint32_t kVoxelGridMax = 512;

    /// Smallest world span, metres. Below this a macro-chunk is sub-millimetre
    /// and the quantised density band degenerates.
    inline constexpr float kVoxelWorldSpanMin = 1.0f;

    /// Streaming radius, metres. The lower bound is roughly one macro-chunk at
    /// the default world scale -- below it the camera outruns its own resident
    /// set. The upper bound is past the diagonal of the default world, i.e.
    /// "stream nothing out", which is a legitimate thing to ask for on a small
    /// scene and is what streamingEnabled = false expresses more directly.
    inline constexpr float kStreamingRadiusMin = 32.0f;
    inline constexpr float kStreamingRadiusMax = 4096.0f;

    /// Hysteresis band, metres. Zero is permitted and is a boundary-thrash bug
    /// waiting to happen, so the minimum is one macro-chunk's worth.
    inline constexpr float kStreamingEvictMarginMin = 16.0f;
    inline constexpr float kStreamingEvictMarginMax = 2048.0f;
}
