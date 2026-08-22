#pragma once
#include <DirectXMath.h>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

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

    // ========================================================================
    // CSG -- HOW ONE VOLUMETRIC MODIFIER COMBINES WITH THE FIELD BENEATH IT.
    //
    // Shared by every 3D modifier (rock, sphere, cave). The 2D terrain layers
    // have their own operator set (TerrainBlendOp, further down) and the two are
    // deliberately NOT the same enum: a canvas layer combines HEIGHTS, this
    // combines SIGNED DISTANCES, and "Sub" means something different in each.
    // One enum would make that difference invisible at the call site.
    //
    // THE FIELD IS DENSITY, WHICH IS AN INVERTED DISTANCE.
    //
    // Every operator below is stated in the usual SDF form -- distance, negative
    // inside -- and then flipped, because this engine stores uint8 DENSITY where
    // solid is the HIGH value:
    //
    //     union      min(dA, dB)      ->  max(densA, densB)
    //     subtract   max(dA, -dB)     ->  min(densA, invert(densB))
    //     intersect  max(dA, dB)      ->  min(densA, densB)
    //
    // Getting a flip wrong does not crash or fail to mesh -- it produces a
    // plausible solid where a hole was asked for. See density_csg.cuh, which
    // spends considerable space on exactly this.
    //
    // THE SMOOTH VARIANTS take their k from the modifier's existing
    // `blendRadius` field rather than from a second "smoothness" one. The two
    // would mean the same thing, and a pair of fields that must agree is a pair
    // that silently disagrees -- a user who sets one and not the other gets a
    // hard edge from a mode named Smooth, with nothing to explain it.
    //
    // The numbering is written into the .scene file. Do not renumber; append.
    // ========================================================================
    enum class VoxelBlendMode : uint32_t {
        /// max(density). The default, and what every modifier did before this
        /// enum existed.
        Union = 0,

        /// min(density, inverted). Carves this shape out of what is beneath.
        Subtract = 1,

        /// min(density). Keeps only what BOTH contain.
        ///
        /// SCOPED TO THIS MODIFIER'S OWN CHUNKS -- see the note in
        /// stampPlacementsInto(). A literal global intersect would delete every
        /// chunk the shape does not reach, which is the entire rest of the
        /// world, and is never what a local modifier is reached for.
        Intersect = 2,

        /// Union with a polynomial smooth-min of width `blendRadius`, so the
        /// two surfaces meet in a fillet rather than a crease.
        SmoothUnion = 3,

        /// Subtract with the same fillet. What makes a cave mouth read as a cave
        /// rather than as a drilled hole.
        SmoothSubtract = 4,

        Count
    };

    inline constexpr const char* kVoxelBlendModeNames[] = {
        "Union", "Subtract", "Intersect", "Smooth Union", "Smooth Subtract"
    };
    static_assert(std::size(kVoxelBlendModeNames) == static_cast<size_t>(VoxelBlendMode::Count),
                  "kVoxelBlendModeNames is out of step with VoxelBlendMode");

    /// True when the mode reads `blendRadius`. The inspector greys the slider
    /// out on a false, rather than leaving a control that visibly does nothing.
    inline constexpr bool voxelBlendModeIsSmooth(VoxelBlendMode mode) {
        return mode == VoxelBlendMode::SmoothUnion
            || mode == VoxelBlendMode::SmoothSubtract;
    }

    /// Clamps an authored or hand-edited index into the enum, exactly as
    /// toTerrainBlendOp() does and for the same reason: a .scene file is
    /// user-editable text, and this value reaches a switch in a kernel.
    inline constexpr VoxelBlendMode toVoxelBlendMode(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelBlendMode::Count))
             ? static_cast<VoxelBlendMode>(index)
             : VoxelBlendMode::Union;
    }

    // ------------------------------------------------------------------------
    // WHERE A MODIFIER SITS IN THE CSG STACK.
    //
    // CSG IS ORDER-DEPENDENT AND THE ORDER MUST NOT COME FROM entt.
    //
    // Subtracting a cave and then unioning a boulder is not the same world as
    // unioning the boulder and then subtracting the cave. So the evaluation
    // order is authored, exactly as the 2D canvas stack's is -- and for exactly
    // the same reason spelled out on VoxelHeightmapComponent::layerOrder:
    // entt's iteration order is an implementation detail that changes when a
    // component is added, when one is removed, and when a pool is compacted.
    //
    // That also rules out "the order the Outliner shows", which today is a plain
    // registry::view walk and inherits every one of those properties. A stack
    // keyed off it would produce terrain that differs between one run and the
    // next and between a scene and the same scene reloaded -- silently, and
    // worst on the scenes with the most modifiers in them.
    //
    // Ties break on the entity UUID, which survives a save/load and the
    // Play/Stop snapshot round trip where an entt handle would not.
    //
    // The two fields this implies -- layerOrder and blendMode -- are repeated
    // flat on each modifier rather than nested in a shared sub-struct. That
    // follows the rest of this file: every component here is a flat POD the
    // serialiser writes field by field, and a nested member would make the
    // access path (sphere->csg.blendMode) disagree with the heightmap layer's
    // equivalent (heightmap->layerOrder) for no gain.
    // ------------------------------------------------------------------------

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
        ///
        /// This is also the `k` the SmoothUnion/SmoothSubtract blend modes use.
        /// One field rather than a separate `smoothness`: the two would mean the
        /// same number, and a pair that must agree is a pair that eventually
        /// disagrees.
        float blendRadius = 0.0f;

        /// How this rock combines with the field beneath it. See VoxelBlendMode.
        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        /// Position in the CSG stack; lower evaluates first. See the block above
        /// VoxelBlendMode for why this is authored rather than taken from entt
        /// or from the Outliner.
        int32_t layerOrder = 0;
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
        ///
        /// Doubles as the `k` for the smooth blend modes; see the rock's note.
        float blendRadius = 0.0f;

        /// How this sphere combines with the field beneath it.
        ///
        /// Union by default, and worth leaving there while the sphere is being
        /// used as the pipeline's ground truth: every mode but Union bends the
        /// result away from the analytic |p - c| - r this shape exists to state.
        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        /// Position in the CSG stack; lower evaluates first.
        int32_t layerOrder = 0;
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
    // CAVE -- the subtractive modifier, and the reason the world is hybrid.
    //
    // Every other voxel component ADDS to the density field, and everything a
    // purely additive world contains can be expressed as a height: for each
    // column, where does the solid stop. That is why terrain lives on a 2D
    // canvas now (compute::svo::TerrainCanvas) and costs no pages at all.
    //
    // This component is the exception, and it is the ONLY kind of exception
    // there is. A void carved below a surface makes that column's occupancy
    // stop being a single number -- solid, then air, then solid again -- and no
    // heightfield can say that. So a cave is what PROMOTES a macro-chunk from
    // 2.5D to real 3D voxels:
    //
    //   1. Its world AABB becomes a macro-chunk range (collectPromotionBounds).
    //   2. Every chunk in that range gets a real page allocated.
    //   3. Those pages are seeded from the canvas height, so there is ground.
    //   4. This shape is subtracted out of them.
    //
    // Steps 2-4 fall out of the existing rebuild-and-restamp path; only the
    // seeding in step 3 is new. The tile renderer suppresses the 2.5D tile for
    // any column holding a real page, and the boundary chunks are pinned to
    // LOD0, so the mouth of the cave meets the surrounding ground without a
    // crack. See voxelRenderManager.cpp and render.cu.
    //
    // WHY IT IS A SEPARATE COMPONENT FROM THE SPHERE, given the fields match:
    // the two reach kernels applying opposite CSG operators. Sharing a struct
    // would make "does this add or remove" a property of which system happened
    // to pick the entity up, which is exactly the sort of thing that produces a
    // cave welded shut into a boulder.
    // ------------------------------------------------------------------------
    struct VoxelCaveComponent {
        /// Void radius in metres, before core::transform::scale. A non-uniform
        /// scale stretches it into an ellipsoid, which is how a tunnel rather
        /// than a bubble is authored.
        float radius = 12.0f;

        /// Centre in local metres, applied before the transform. Non-zero pushes
        /// the void off the entity's own origin.
        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };

        /// Smooth-SUBTRACTION distance in metres. Rounds the fillet where the
        /// void meets rock; zero gives a hard cut, which reads as a drilled hole
        /// rather than a cave. Defaults non-zero for that reason -- unlike the
        /// additive modifiers, whose default is a hard union because a blend
        /// there would be a surprise.
        float blendRadius = 2.0f;

        /// SmoothSubtract by default, which is what this component did before
        /// the mode was authorable -- the default has to preserve the behaviour
        /// of every cave already in a saved scene, not inherit the enum's zero.
        /// Setting it to Union turns the cave into a solid blob, which is a
        /// legitimate thing to want and a very confusing thing to get by
        /// accident.
        VoxelBlendMode blendMode = VoxelBlendMode::SmoothSubtract;

        /// Position in the CSG stack; lower evaluates first. A cave usually
        /// wants to sit ABOVE the shapes it carves, which is what a higher
        /// number means here.
        int32_t layerOrder = 0;
    };

    // --- Authoring range for VoxelCaveComponent ------------------------------

    /// A cave smaller than a voxel cannot be meshed and a cave larger than a
    /// hundred metres promotes more chunks than the page pool wants to hold --
    /// at the default grid a 100 m sphere is already ~343 chunks.
    inline constexpr float kCaveRadiusMin = 0.5f;
    inline constexpr float kCaveRadiusMax = 100.0f;

    /// Local-space centre offset, metres. Bounded like a radius because it moves
    /// the field the same way and enters the same promotion box.
    inline constexpr float kCaveOffsetLimit = 100.0f;

    inline constexpr float kCaveBlendMin = 0.0f;
    inline constexpr float kCaveBlendMax = 8.0f;

    // ========================================================================
    // THE CSG EXPRESSION TREE
    //
    // Everything from here to kMaxCsgDepth is the AST model: an expression
    // *tree* of operator and primitive nodes, replacing the flat, order-sorted
    // stack that layerOrder above describes.
    //
    // WHY A TREE AT ALL. The sorted list can express exactly one shape of
    // expression -- (((base o S1) o S2) o S3), left-deep, one operand per
    // operator. It cannot say Subtract(Union(A,B), Union(C,D)); it cannot say
    // "these two caves, smooth-unioned with each other, then subtracted as one
    // void"; and because the operator lives on the SHAPE (a cave is inherently
    // subtractive), form and operation cannot be separated.
    //
    // THE OLD FIELDS ARE STILL HERE AND STILL AUTHORITATIVE. blendMode and
    // layerOrder on the shape components above are what RockModifierSystem
    // dispatches from today, and they stay until the bytecode evaluator lands
    // and the old path is deleted wholesale. An entity may carry both: the
    // node components below are inert with respect to the current dispatch, and
    // a scene with no VoxelNodeComponent anywhere is a scene with no tree.
    // Deleting the flat fields before there is something to evaluate the tree
    // WITH would leave the world unbuildable, which is why the two coexist
    // rather than one replacing the other in a single step.
    //
    // See docs/astCsg/design.md for the full derivation. The three headline
    // consequences, because they explain the field choices below:
    //
    //   * Evaluation moves from uint8 density into float distance, so a tree
    //     can be composed without requantising at every interior node.
    //   * The operator becomes its own node, so a shape is no longer inherently
    //     additive or subtractive.
    //   * Parent-child transforms are cascaded ON THE CPU into absolute
    //     matrices; the GPU never sees a hierarchy. See compute/svo/csgTree.h.
    // ========================================================================

    // ------------------------------------------------------------------------
    // Present on EVERY node in a CSG tree, primitive or operator or layer. Its
    // presence is what makes an entity part of the voxel expression at all --
    // an entity with a VoxelSphereComponent and no VoxelNodeComponent is a
    // modifier on the old flat stack and nothing more.
    //
    // THE TRANSFORM REINTERPRETATION LIVES HERE, and it is the one thing in
    // this file that changes the meaning of a component it does not name: on an
    // entity carrying this, core::transform is the LOCAL transform, expressed
    // in the parent operator's frame. On a root the parent frame is identity,
    // so local and global coincide. A mesh entity's transform is still world;
    // nothing in the renderer, the physics or the gizmo changes for anything
    // that is not a CSG node.
    //
    // The composed global is NOT stored here. It is derived state with one
    // writer -- CsgTree -- for the reason parentOf is derived rather than
    // authored: a cached global on the component is a second copy that goes
    // stale silently, and a stale global is self-consistently wrong (§12.1 R8).
    // ------------------------------------------------------------------------
    // THERE IS NO ROOT JOIN. rootOrder, rootOp and rootBlendRadius used to live
    // here, and their removal is the whole of what makes the tree an ABSOLUTE
    // expression rather than a layer stack with extra steps.
    //
    // They existed because the compiler seeded every program with the chunk's
    // existing density and folded each root onto it, so "how does this root meet
    // what is beneath it" was a real question with an authorable answer. Nothing
    // is beneath a root any more -- the root IS the density (see
    // csgCompiler.cpp) -- so the three fields had exactly one remaining meaning
    // between them: which of several roots is written first. Union is
    // commutative under min, so that is not a meaning at all.
    //
    // Anything a root join could express, an operator expresses better and
    // visibly: a carve layer is a Subtract node with the carved thing in slot B,
    // which is a row in the Outliner rather than a combo box three panels away.
    struct VoxelNodeComponent {
        /// Nodes produce no geometry on their own and are evaluated bottom-up,
        /// so muting one mutes its whole subtree without unparenting it. A muted
        /// node compiles to EMPTY, which costs nothing -- hiding a 400 MiB
        /// frozen layer is a recompile, not a deallocation.
        bool enabled = true;

        /// Editor-only; the compiler does not read it. Serialised so a tree does
        /// not come back from a save fully expanded.
        bool expandedInOutliner = true;
    };

    // ------------------------------------------------------------------------
    // A PROCEDURAL LAYER -- the ONLY thing in the voxel world that has a blend
    // mode.
    //
    // ============================ WHY THIS EXISTS ===========================
    //
    // An AST is an ABSOLUTE expression: its root is the density, full stop.
    // That is what makes it composable and what makes the interpreter a pure
    // function of position. It also means two independent trees have nothing to
    // say to each other -- "sphere" and "cave system" are both absolute, and
    // there is no operator between them because neither is beneath the other.
    //
    // The old answer was a root join on every node, which put a blend mode on
    // things that are not joins (a Sphere is a shape, not a relationship) and
    // made the composition invisible: three roots whose Outliner rows looked
    // identical could be a union, a carve and an intersection depending on a
    // combo box in another panel.
    //
    // The layer is the answer instead. It is the one place a blend mode belongs,
    // because it is the one thing that IS a relationship: "this whole evaluated
    // tree, joined onto everything beneath it, like so". Its subtree stays pure;
    // nothing inside it knows it is in a layer.
    //
    //     world := substrate                                (canvas, frozen)
    //     for each layer in order:  world := blend(world, eval(layer.content))
    //
    // THE SUBSTRATE IS NOT ONE OF THESE. VoxelLayerComponent (Canvas, Frozen) is
    // the base of the world and has no blend mode at all -- there is nothing
    // beneath it to blend WITH. It is layer zero by construction, not by
    // ordering.
    // ------------------------------------------------------------------------
    struct ProceduralLayerComponent {
        /// How the whole evaluated subtree meets everything beneath it. The one
        /// surviving blend mode in the voxel world.
        VoxelBlendMode blendMode = VoxelBlendMode::Union;

        /// Fillet width in WORLD metres, read only by the smooth modes. Kept
        /// rather than cleared when the mode changes, so flipping to Union and
        /// back does not lose it.
        float blendRadius = 0.0f;

        /// THE AST THIS LAYER OWNS, by entity UUID. 0 is an empty layer, which
        /// is legal and compiles to nothing -- a layer is created before its
        /// contents exist, exactly as an operator is.
        ///
        /// A UUID and not an entt handle, for the reason every other edge in
        /// this file is: it goes in the .scene file and must survive the
        /// Play/Stop snapshot round trip, where a registry index would name a
        /// different object afterwards.
        uint64_t content = 0;

        /// Position in the layer stack; lower composites first. Ties break on
        /// the entity UUID.
        ///
        /// NOT A BLEND SETTING, which is why it survives the purge that took
        /// layerOrder off the shapes. Subtract and Intersect are order-dependent
        /// -- "cave layer carves rock layer" and "rock layer carves cave layer"
        /// are different worlds -- and UUIDs are random, so without an authored
        /// order which one happens would be arbitrary. Stable-but-arbitrary is
        /// the failure this codebase already refuses everywhere it sorts.
        int32_t layerOrder = 0;
    };

    // ------------------------------------------------------------------------
    // An entity that COMBINES two operands. Carries no shape of its own.
    //
    // SLOTS ARE UUIDs, NOT entt HANDLES, and that is the same argument
    // RockKey already makes: a tree edge goes in the .scene file and must
    // survive the Play/Stop snapshot round trip, where an entt::entity is a
    // registry index that names a different object afterwards.
    //
    // SLOTS ARE ORDERED AND NAMED, not a child list. A and B are asymmetric for
    // Subtract -- which is the whole point -- and an operator with an empty slot
    // is legal and compiles as if that operand were EMPTY, so the Outliner can
    // create the operator before either operand is dropped in.
    //
    // ARITY IS FIXED AT TWO. An n-ary union node duplicates what the tree
    // already says (Union(A, Union(B,C))), and it makes smooth blending
    // ambiguous: smooth-min is not associative, so smin(a, smin(b,c,k), k) is a
    // genuinely different surface from smin(smin(a,b,k), c, k). The Outliner may
    // still PRESENT a right-leaning chain as a flat list; that is a view
    // concern and not a data one.
    // ------------------------------------------------------------------------
    struct VoxelOperatorComponent {
        /// Which operator joins the two operands. Reuses the authored enum
        /// unchanged, so the numbering pinned by rockContracts.h's static_asserts
        /// covers the tree as well as the stack.
        VoxelBlendMode op = VoxelBlendMode::Union;

        /// Operand slots, by entity UUID. 0 is an empty slot.
        uint64_t operandA = 0;
        uint64_t operandB = 0;

        /// Smooth-min/max k in WORLD metres. It moves here from the shapes
        /// because it is a property of the JOIN and not of either operand: two
        /// shapes cannot disagree about how wide the fillet between them is.
        float blendRadius = 0.0f;
    };

    // ------------------------------------------------------------------------
    // A LEAF. Names which shape component holds this node's parameters.
    //
    // Redundant with "which shape component is present", and deliberately so.
    // Two things fall out of stating it once, explicitly:
    //
    //   * The tree service dispatches bounds off one enum instead of probing
    //     five component pools per node per rebuild, and a primitive added
    //     later fails to compile in the one switch rather than silently
    //     bounding to nothing in whichever probe chain forgot it.
    //   * It is the type-level home for the scale asymmetry. A LEAF MAY BE
    //     SCALED NON-UNIFORMLY -- that is literally how a tunnel is authored,
    //     by stretching an ellipsoid -- because a leaf has no children beneath
    //     it to shear. An OPERATOR may not, because TRS o TRS is not TRS the
    //     moment a non-uniform scale sits above a rotation, and the composed
    //     matrix then carries shear that (position, rotation, scale) has
    //     nowhere to put. See csgTree.h, which clamps it.
    // ------------------------------------------------------------------------
    enum class VoxelPrimitiveKind : uint32_t {
        Sphere   = 0,   ///< VoxelSphereComponent -- exact, the ground truth shape
        Rock     = 1,   ///< VoxelRockComponent -- the noisy one
        Box      = 2,   ///< VoxelBoxComponent
        Cylinder = 3,   ///< VoxelCylinderComponent
        Capsule  = 4,   ///< VoxelCapsuleComponent
        Count
    };

    inline constexpr const char* kVoxelPrimitiveKindNames[] = {
        "Sphere", "Rock", "Box", "Cylinder", "Capsule"
    };
    static_assert(std::size(kVoxelPrimitiveKindNames) == static_cast<size_t>(VoxelPrimitiveKind::Count),
                  "kVoxelPrimitiveKindNames is out of step with VoxelPrimitiveKind");

    /// Clamps a hand-edited index into the enum, exactly as toVoxelBlendMode()
    /// does and for the same reason: a .scene file is user-editable text and
    /// this value selects which support function bounds the node.
    inline constexpr VoxelPrimitiveKind toVoxelPrimitiveKind(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelPrimitiveKind::Count))
             ? static_cast<VoxelPrimitiveKind>(index)
             : VoxelPrimitiveKind::Sphere;
    }

    struct VoxelPrimitiveComponent {
        VoxelPrimitiveKind kind = VoxelPrimitiveKind::Sphere;
    };

    // ------------------------------------------------------------------------
    // THE NEW PRIMITIVES.
    //
    // Three more flat PODs beside the existing ones, following the same
    // conventions: metres and not voxels, local space with the transform
    // applied afterwards, authoring ranges declared adjacent.
    //
    // All three are exact SDFs (the standard closed forms), which matters for
    // the reason VoxelSphereComponent documents at length: they are
    // 1-Lipschitz, so the narrow-band quantisation and every bound in the
    // design's §2 are valid without a fudge factor. DO NOT ADD NOISE TO ANY OF
    // THEM -- the rock is the engine's noisy primitive and already exists.
    // ------------------------------------------------------------------------
    // ------------------------------------------------------------------------
    // AUTHORED SIZES ARE FULL SIZES. THE SDFs WANT HALVES.
    //
    // `extents` is the whole span of the box and `height` the whole height of
    // the cylinder -- what an artist means by "a four-metre pillar", and what
    // the inspector shows. Every closed-form SDF takes half of those instead,
    // because the standard forms are written about the origin.
    //
    // THE HALVING HAPPENS IN EXACTLY ONE PLACE: where a leaf's GPU parameters
    // are built, in compute/svo/csgCompiler.cpp. Doing it at each point of use
    // would put a `* 0.5f` in the bounds code, in the compiler and in the
    // kernel -- and the copy that got left out would be a shape twice the size
    // in whichever field forgot it, which reads as a bounds bug from one side
    // and a maths bug from the other.
    // ------------------------------------------------------------------------
    struct VoxelBoxComponent {
        /// FULL size in local metres, pre-transform: the box spans this, not
        /// twice it.
        DirectX::XMFLOAT3 extents{ 8.0f, 8.0f, 8.0f };

        /// Rounds the corners and edges INWARD; 0 is a hard box.
        ///
        /// The rounded form is sdBox(p, half - r) - r, which keeps the outer
        /// size at `extents` -- so raising this does not grow the shape, it
        /// carves the corners off it. Clamped to half the smallest extent, past
        /// which the box would turn inside out.
        float cornerRadius = 0.0f;

        /// Centre in local metres, applied before the transform. Same role as
        /// the sphere's: it parks a face on a chunk plane on purpose.
        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    struct VoxelCylinderComponent {
        float radius = 4.0f;

        /// FULL height, along LOCAL +Y -- the engine's up axis. Rotate the
        /// entity to lay it on its side.
        float height = 16.0f;

        /// Rounds the rim inward exactly as the box's does: the cylinder stays
        /// `radius` wide and `height` tall.
        float cornerRadius = 0.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    struct VoxelCapsuleComponent {
        float radius = 2.0f;

        /// FULL length of the STRAIGHT SECTION, along local +/-Y, not counting
        /// the hemispherical caps. The whole capsule is therefore
        /// `height + 2 * radius` long -- and a height of 0 is exactly a sphere
        /// rather than a degenerate shape, which is what makes the straight
        /// section the useful measure rather than the overall length.
        float height = 12.0f;

        DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
    };

    // --- Authoring ranges for the new primitives -----------------------------
    //
    // Same contract as the rock's and the sphere's: real limits, not slider
    // cosmetics, because these numbers become a chunk footprint. FULL sizes,
    // matching the fields above.

    inline constexpr float kBoxExtentMin = 0.1f;
    inline constexpr float kBoxExtentMax = 200.0f;
    inline constexpr float kBoxCornerMin = 0.0f;
    inline constexpr float kBoxCornerMax = 50.0f;

    inline constexpr float kCylinderRadiusMin = 0.05f;
    inline constexpr float kCylinderRadiusMax = 100.0f;
    inline constexpr float kCylinderHeightMin = 0.1f;
    inline constexpr float kCylinderHeightMax = 400.0f;

    inline constexpr float kCapsuleRadiusMin = 0.05f;
    inline constexpr float kCapsuleRadiusMax = 100.0f;

    /// Zero is legal and meaningful: it is exactly a sphere.
    inline constexpr float kCapsuleHeightMin = 0.0f;
    inline constexpr float kCapsuleHeightMax = 400.0f;

    /// Local-space centre offset for all three, metres. Bounded like a radius
    /// because it moves the field the same way and enters the same box.
    inline constexpr float kPrimitiveOffsetLimit = 100.0f;

    // ------------------------------------------------------------------------
    // A STATIC VOXEL LAYER -- a leaf that reads voxels instead of evaluating an
    // SDF.
    //
    // There is no layer *system*. The entity also carries VoxelNodeComponent,
    // so a layer has `enabled` and can sit in an operator's slot
    // like anything else; reparenting, cycle checks, pruning and the
    // simplification lattice all apply to it without a single special case.
    //
    // Two sources exist today and they are not the same kind of thing, which is
    // why Source is a field rather than two components:
    //
    //   Canvas  the 2.5D terrain heightfield. It compiles to a heightfield
    //           sample, not a voxel read. Promoting it to an entity is what
    //           makes "turn the terrain off" an eye toggle and what makes
    //           Subtract(Sphere, Canvas) -- a shape with the ground bitten out
    //           of it -- expressible at all. Today it is not, at any price.
    //   Frozen  an AST branch collapsed into stored density. Not yet produced;
    //           the freeze pipeline is a later stage. See design.md §10.
    //
    // Two opcodes, one Outliner concept, which is the correct place for that
    // seam to sit.
    // ------------------------------------------------------------------------
    enum class VoxelLayerSource : uint32_t {
        Canvas   = 0,
        Frozen   = 1,
        Imported = 2,
        Count
    };

    inline constexpr const char* kVoxelLayerSourceNames[] = { "Canvas", "Frozen", "Imported" };
    static_assert(std::size(kVoxelLayerSourceNames) == static_cast<size_t>(VoxelLayerSource::Count),
                  "kVoxelLayerSourceNames is out of step with VoxelLayerSource");

    inline constexpr VoxelLayerSource toVoxelLayerSource(uint32_t index) {
        return (index < static_cast<uint32_t>(VoxelLayerSource::Count))
             ? static_cast<VoxelLayerSource>(index)
             : VoxelLayerSource::Canvas;
    }

    struct VoxelLayerComponent {
        VoxelLayerSource source = VoxelLayerSource::Frozen;

        /// The layer's OWN quantisation half-width, metres. Zero means "use the
        /// world's". It is per layer rather than global because a freeze is the
        /// one place the float-domain evaluation is forced back through a lossy
        /// uint8 round trip, and the band is what buys back the reach a parent
        /// smooth operator needs. 0 until a freeze sets it.
        float bandMetres = 0.0f;

        /// Which LODs the layer stores. The mesher reads all three.
        uint32_t lodMask = 0x7;

        /// Bumped by a re-freeze, so a consumer can tell "the same layer, new
        /// contents" from "a different layer".
        uint64_t contentGeneration = 0;
    };

    /// Maximum depth of an authored CSG tree. Below this the interpreter's
    /// stack budget is provable; above it a reparent is refused with a message.
    /// Far past any authored tree: a BALANCED tree of depth 32 has four billion
    /// leaves, and a left-deep one of any depth needs a stack of two.
    inline constexpr int kMaxCsgDepth = 32;

    // ------------------------------------------------------------------------
    // THE SCULPT LAYER, as the scene file carries it.
    //
    // Manual brush strokes are not entities and not components -- they are a
    // per-texel height delta over the whole terrain canvas, owned by
    // compute::svo::PersistentSculptLayer. This is the serialisable form: a POD
    // in engine_core, so the serialiser (which sits below the compute layer and
    // may not name a type from it) can write it.
    //
    // WHY ONLY A RECT AND NOT THE WHOLE BUFFER
    //
    // The delta buffer is 256 MB at the default 8192 canvas. Writing that into a
    // .scene file for four brush strokes is not a thing to do, so what is stored
    // is the smallest rect known to contain every non-zero delta -- the sculpt
    // layer's touchedExtent(). A scene nobody has sculpted stores nothing at all
    // and this block is absent from the file.
    //
    // WHY THE RESOLUTION IS STORED WITH IT
    //
    // The deltas are indexed by canvas texel. Replaying them into a canvas of a
    // different resolution would smear every stroke by however much the grids
    // disagree, and there is no meaningful resampling of "the user pushed this
    // point down by 3 m" onto a different grid. So the resolution is recorded
    // and a mismatch refuses the replay rather than corrupting the terrain --
    // the same stance PersistentSculptLayer::ensureAllocated() takes when the
    // resolution changes underneath a live buffer.
    // ------------------------------------------------------------------------
    struct SculptLayerData {
        /// Half-open canvas-texel rect: [minX, maxX) x [minZ, maxZ).
        int32_t minX = 0, minZ = 0;
        int32_t maxX = 0, maxZ = 0;

        /// Canvas edge the deltas were captured against.
        uint32_t resolution = 0;

        /// (maxX - minX) * (maxZ - minZ) floats, row-major in Z then X. World
        /// metres, added on top of whatever the procedural stack composited.
        std::vector<float> deltas;

        /// Set once the strokes have been pushed back into a live canvas. False
        /// is what a freshly loaded scene carries, and is the signal to replay;
        /// it lives in the struct rather than beside it precisely so that
        /// loading a scene -- which rebuilds the whole registry context -- resets
        /// it for free.
        bool replayed = false;

        bool isEmpty() const {
            return deltas.empty() || maxX <= minX || maxZ <= minZ;
        }

        uint32_t width()  const { return isEmpty() ? 0u : static_cast<uint32_t>(maxX - minX); }
        uint32_t height() const { return isEmpty() ? 0u : static_cast<uint32_t>(maxZ - minZ); }
    };

    // ------------------------------------------------------------------------
    // TERRAIN -- a layer on a 2D canvas, not a modifier in the density field.
    //
    // NOT the same class of object as VoxelRockComponent and
    // VoxelSphereComponent, and the previous two attempts at this both failed by
    // assuming it was.
    //
    // Attempt one made terrain the world's BASE FIELD, voxelised once at startup
    // by a separate pipeline. Every edit then had to be restored against it, so
    // a world with no heightmap could not be edited at all; nothing could move,
    // remove, undo or serialise it; and it was dispatched over the whole grid, so
    // it could not stream.
    //
    // Attempt two made it a modifier like the others -- registered, movable,
    // removable, restamped. That fixed the authoring, and could not fix the
    // arithmetic: the default world is 128 x 20 x 128 = 327,680 macro-chunks, a
    // heightmap covers all of them, and the page pool holds 32,768. So it
    // applied itself only to chunks that were already resident, which meant
    // terrain existed exactly where something else had already paid for a page
    // and nowhere else.
    //
    // The mistake both share is spending a third dimension on a function of two.
    // A heightfield IS a function of world X and Z; voxelising it stores
    // "solid, all the way down" one voxel at a time. So terrain now composites
    // onto a 2D G-buffer -- an R32F height and an R8G8 cover/material, see
    // compute::svo::TerrainCanvas -- and a macro-chunk is PROMOTED to real
    // voxels only where something genuinely non-heightfield lives in it: a cave,
    // an overhang, an arch. A pure heightfield costs zero pages.
    //
    // WHAT THIS COMPONENT IS, THEN
    //
    // One layer in a sorted compositing stack. It carries where it reaches
    // (the footprint AABB), what it is (a texture URI, an amplitude, a base
    // height), where it sits in the stack (layerOrder) and how it merges with
    // what is beneath (blendOp).
    //
    // The transform is deliberately NOT consulted. Rotating a heightfield out of
    // the XZ plane stops it being one; the footprint and baseHeight place it.
    // ------------------------------------------------------------------------

    // ------------------------------------------------------------------------
    // HOW A TERRAIN LAYER MERGES INTO THE ONE BENEATH IT.
    //
    // Lives here rather than beside the compositor for the same reason
    // VoxelRenderMode and TextureChannel do: it is an AUTHORED value that ends
    // up in a .scene file, and engine_core -- which owns the serialiser -- sits
    // below the compute layer and may not name a type from it. The kernel-side
    // numbering in src/kernels/terrain_canvas.cu is pinned to this one by
    // static_assert in compute/svo/canvasContracts.h.
    //
    // ALL FOUR EVALUATE THE SAME FIELD and differ only in the merge:
    //
    //     layerH = baseHeight + amplitude * sample(u, v)
    //
    // so an author who wants a pure additive delta sets baseHeight to 0, and one
    // who wants an absolute surface sets it to where the surface sits. Making
    // the ops differ in the merge alone is what lets the stack be REORDERED
    // without every layer's authored numbers meaning something different
    // afterwards -- which matters, because layerOrder is an integer a user drags
    // around in the inspector.
    //
    // The numbering is written into the .scene file. Do not renumber it; append.
    // ------------------------------------------------------------------------
    enum class TerrainBlendOp : uint32_t {
        /// h += layerH. The bottom of a stack over a canvas cleared to its
        /// floor, and the natural op for detail stacked on a base.
        Add = 0,

        /// h -= layerH. Carves valleys, riverbeds and quarries. Drive the result
        /// below the world floor and the texel becomes a HOLE -- which is the 2D
        /// half of how a cave mouth is punched through the canvas before the 3D
        /// promotion takes over inside it.
        Sub = 1,

        /// h = max(h, layerH), smoothed by blendRadius. Plateaus and mesas: the
        /// layer raises ground below it and leaves higher ground alone.
        Max = 2,

        /// h = min(h, layerH), smoothed by blendRadius. Ceilings and cuts.
        Min = 3,

        Count
    };

    inline constexpr const char* kTerrainBlendOpNames[] = { "Add", "Subtract", "Max", "Min" };
    static_assert(std::size(kTerrainBlendOpNames) == static_cast<size_t>(TerrainBlendOp::Count),
                  "kTerrainBlendOpNames is out of step with TerrainBlendOp");

    /// Clamps an authored or hand-edited index into the enum, exactly as
    /// toTextureChannel() and toVoxelRenderMode() do, and for the same reason:
    /// a .scene file is user-editable text and a 7 has to land somewhere
    /// defined. This one reaches a switch in a kernel, where "somewhere defined"
    /// is not something to leave to chance.
    inline constexpr TerrainBlendOp toTerrainBlendOp(uint32_t index) {
        return (index < static_cast<uint32_t>(TerrainBlendOp::Count))
             ? static_cast<TerrainBlendOp>(index)
             : TerrainBlendOp::Add;
    }

    struct VoxelHeightmapComponent {
        /// The height texture, by URI, resolved through AssetManager exactly as
        /// MeshAssetComponent's mesh is. Empty means the component contributes
        /// nothing -- it is authored but not yet pointed at anything.
        std::string heightmapUri;

        /// Texture dimensions. Needed by the loader before the file is read, so
        /// they are authored rather than discovered; a raw .r32 heightfield
        /// carries no header to read them from.
        uint32_t heightmapWidth  = 4097;
        uint32_t heightmapHeight = 4097;

        /// Metres of vertical range the texture's full 0..1 sample maps onto.
        float amplitude = 300.0f;

        /// World Y, in metres, that a sample of 0 sits at. The surface is
        /// baseHeight + amplitude * sample, so these two together place the
        /// terrain in the world without reference to the grid's extent -- which
        /// is what lets the world be resized without moving the ground.
        float baseHeight = -50.0f;

        /// World-space AABB the stamp is confined to. Voxels outside it are not
        /// touched, so several heightmaps can tile a world, or one can cover a
        /// valley floor while the rest of the scene stays empty.
        DirectX::XMFLOAT3 footprintMin{ -1000.0f,  -50.0f, -1000.0f };
        DirectX::XMFLOAT3 footprintMax{  1000.0f,  250.0f,  1000.0f };

        /// Smooth-union distance in metres into whatever is already there.
        /// Defaults to a hard union like the sphere's: terrain that blended into
        /// every rock sitting on it by default would be surprising.
        float blendRadius = 0.0f;

        // --- Compositing stack -------------------------------------------
        //
        // A heightmap is no longer a thing that is voxelised. It is a LAYER in
        // a 2D compositing stack painted onto the terrain canvas, and the two
        // fields below are what make a stack out of a set.
        //
        // WHY layerOrder EXISTS AT ALL
        //
        // The layers are found by walking an entt registry, and entt's iteration
        // order is an implementation detail: it changes when a component is
        // added, when one is removed, and when the pool is compacted. A
        // destructive stack composited in that order produces terrain that
        // differs between one run and the next, and -- worse, because it is the
        // one a user reports -- between a scene and the same scene reloaded.
        //
        // So the stack is sorted by (layerOrder, entity UUID) before any
        // dispatch, and this integer is the authored half of that key. Ties
        // break on the UUID, which is stable across a save/load and across the
        // Play/Stop snapshot round trip; the entity handle would not be.

        /// Position in the compositing stack. Lower composites FIRST, so a
        /// higher number sits on top and can carve into what is underneath.
        /// Signed so a layer can be pushed below an existing base without
        /// renumbering everything above it.
        int32_t layerOrder = 0;

        /// TerrainBlendOp, as its underlying type. Stored as the raw integer
        /// rather than the enum so the struct stays a POD of plain scalars, and
        /// clamped through toTerrainBlendOp() on load.
        uint32_t blendOp = static_cast<uint32_t>(TerrainBlendOp::Add);

        /// Written into the canvas material channel by every texel this layer
        /// touches. Last writer in STACK order wins, which is well defined
        /// precisely because the stack is sorted.
        uint32_t materialId = 0;
    };


    // --- Authoring range for VoxelHeightmapComponent -------------------------

    /// Metres of vertical range. The upper bound is the default world's full
    /// height; past it the terrain is clipped by the grid rather than shaped by
    /// the texture.
    inline constexpr float kHeightmapAmplitudeMin = 0.0f;
    inline constexpr float kHeightmapAmplitudeMax = 4000.0f;

    /// Smooth-union distance in metres, matching the other two modifiers.
    inline constexpr float kHeightmapBlendMin = 0.0f;
    inline constexpr float kHeightmapBlendMax = 8.0f;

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
        /**
         * @brief RETIRED. Was: discrete shell voxels, one instanced cube per
         *        surface voxel.
         *
         * ⚠️ THE NUMBER IS BURNED RATHER THAN REUSED, and for the same reason
         * CSG_OP_PUSH_DENSITY's is: a .scene file on disk may still carry a 0,
         * and a recycled index is the kind of drift that produces a plausible
         * picture instead of a refusal. toVoxelRenderMode() maps it to
         * SmoothMesh, which is the only mode there is.
         */
        RetiredCubes = 0,

        /// Marching Cubes surface, LOD-banded and VRAM-budgeted.
        SmoothMesh = 1,

        Count
    };

    inline constexpr const char* kVoxelRenderModeNames[] = { "(retired)", "Smooth Mesh" };
    static_assert(std::size(kVoxelRenderModeNames) == static_cast<size_t>(VoxelRenderMode::Count),
                  "kVoxelRenderModeNames is out of step with VoxelRenderMode");

    /// Clamps an authored or hand-edited index into the enum, exactly as
    /// toTextureChannel() does and for the same reason: a .scene file is
    /// user-editable text and a 7 has to land somewhere defined.
    inline constexpr VoxelRenderMode toVoxelRenderMode(uint32_t index) {
        // Everything lands on SmoothMesh now, including the burned 0 an older
        // scene may carry. There is no second mode to clamp into.
        (void)index;
        return VoxelRenderMode::SmoothMesh;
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
        ///
        /// SmoothMesh is the default. Cubes is the diagnostic view -- it shows
        /// what the density field literally contains -- and defaulting to it
        /// meant every new scene paid for the Cubes pool whether or not anyone
        /// looked at it. See PingPongMeshCache's handle table.
        VoxelRenderMode renderMode = VoxelRenderMode::SmoothMesh;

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

        // --- Cached mesh budget -----------------------------------------------
        //
        // The density pool above decides how much of the world is REAL. These
        // decide how much of it has baked geometry standing by, which is a
        // separate and larger cost: a surface chunk measures ~7,700 vertices at
        // LOD0 and 1.31x that across all three LODs, at 60 bytes each.
        //
        // Two mechanisms, and they are not interchangeable:
        //
        //   The RINGS are a quality policy. Past lod0MaxDistance a chunk has no
        //   business holding LOD0 geometry, whatever the budget says, because
        //   nothing on screen can resolve it.
        //
        //   The BUDGET is a hard ceiling. When the rings alone do not fit, whole
        //   chunks are evicted furthest-first until they do.
        //
        // Authored rather than derived from the adapter's VRAM, because the
        // mesh pool is one tenant among several and how much of the card it
        // should claim is a project decision, not a query.

        /// Ceiling on the shared mesh pool, in MiB. Turned into a vertex count
        /// at 60 bytes each when the pool is sized.
        uint32_t meshCacheBudgetMB = 1024;

        /// Metres past which a chunk stops keeping LOD0 geometry.
        float lod0MaxDistance = 256.0f;

        /// ...and LOD1. Beyond this a chunk keeps LOD2 only, and past the
        /// streaming radius it is not resident at all.
        float lod1MaxDistance = 512.0f;
    };

    // --- Authoring range for the mesh budget ---------------------------------

    /// 256 MiB is roughly 4.5 million vertices -- about 580 fully-surfaced
    /// chunks at LOD0, which is a small world or a close camera. 8 GiB is past
    /// what any single tenant should claim on a consumer card and exists as a
    /// rail rather than a recommendation.
    inline constexpr uint32_t kMeshCacheBudgetMinMB = 256;
    inline constexpr uint32_t kMeshCacheBudgetMaxMB = 8192;

    /// LOD ring radii, metres. The lower bound is about one macro-chunk at the
    /// default world scale: below it the camera stands outside its own LOD0
    /// ring and the nearest geometry is already coarsened.
    inline constexpr float kLodRingDistanceMin = 16.0f;
    inline constexpr float kLodRingDistanceMax = 8192.0f;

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
