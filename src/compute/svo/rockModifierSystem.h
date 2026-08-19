/**
 * @file rockModifierSystem.h
 * @brief Applies a procedural rock into the voxel world and keeps the LODs honest.
 *
 * The dispatch half of the modifier: page materialisation, kernel launches and
 * mip regeneration. The geometry it acts on comes from rockModifier.h, which
 * stays free of CUDA so it can be tested on a GPU-less machine.
 *
 * WHY THIS IS NOT JUST "LAUNCH A KERNEL"
 *
 * Three things about this engine make a naive apply() wrong in ways that only
 * show up on the second edit:
 *
 *   1. A modifier that can move has to clean up after itself. The field is
 *      destructive -- there is no layer stack -- so writing a rock at B after
 *      writing it at A leaves the rock at A too. Every apply() therefore
 *      rebuilds the union of (chunks touched last time, chunks touched now)
 *      back to bare terrain first, and only then stamps the rock.
 *
 *   1b. Once there is more than one rock, that rebuild is destructive to the
 *      OTHER rocks as well. Restoring a chunk to bare terrain does not know or
 *      care which modifier put the density there, so dragging rock A through a
 *      chunk that rock B also occupies erases B. This is why the system keeps a
 *      registry of every placement rather than one previous footprint: after the
 *      terrain restore, every rock whose footprint meets the rebuilt set is
 *      stamped again. See rebuildAndRestamp().
 *
 *   2. Chunks are frequently not there. EMPTY, SOLID and FALLBACK are states in
 *      the page table, not pages -- there is no memory behind them. A rock in
 *      mid-air, or over the smooth terrain that the heightmap fallback draws,
 *      resolves to a page index that does not exist, and the kernel would write
 *      into whatever page 0xFFFFFFFF happens to alias. They have to be
 *      materialised first.
 *
 *   3. Nothing regenerates the LODs. LOD1 and LOD2 are box-filtered copies of
 *      LOD0 produced once at voxelisation time. Editing LOD0 alone leaves a
 *      rock that exists close up and vanishes as the camera pulls back into the
 *      next distance band.
 *
 * WHAT IT DOES NOT DO
 *
 * Nothing here flags anything for re-meshing, because nothing needs to: the
 * smooth mesh is rebuilt from scratch every frame in
 * VoxelRenderManager::extractSmoothMesh(), driven by the camera and the VRAM
 * governor. Writing the density pool IS the notification. (PageHandle::isDirty
 * exists but is written once by the voxeliser and never read.)
 */

#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/caveContracts.h"
#include "compute/svo/caveModifier.h"
#include "compute/svo/rockContracts.h"
#include "compute/svo/csgEvaluator.h"
#include "compute/svo/densityPager.h"
#include "compute/svo/rockModifier.h"
#include "compute/svo/sphereContracts.h"
#include "compute/svo/sphereModifier.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/voxelizer.h"

#include "scene/transform.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace compute::svo {

    /**
     * @brief Identifies one placed rock for the lifetime of its placement.
     *
     * The editor passes the entity's UUID, so a rock keeps its identity across
     * a save/load and across the Play/Stop snapshot round trip -- an entt handle
     * would not, and the placement it named would be orphaned in the world with
     * nothing left able to move or delete it.
     */
    using RockKey = uint64_t;

    /**
     * @brief The key the runtime debug panel's single rock is placed under.
     *
     * Zero is safe to reserve because core::makeUUID() never returns it.
     */
    inline constexpr RockKey kSingletonRockKey = 0;

    /**
     * @brief Resolves the authored rock plus its transform into kernel parameters.
     *
     * Free function rather than a private member so the conversion can be tested
     * directly. It is worth testing on its own: it inverts the transform and
     * transposes it into the kernel's row-major affine, and getting either wrong
     * yields a rock that is merely mis-oriented -- no crash, no assert, and
     * indistinguishable from a badly authored transform unless you go looking.
     *
     * @param voxelSize World size of one LOD0 voxel, from
     *                  SvoWorldConfig::getVoxelSizeX(). Sets the density band.
     * @param outSingular Set true when the transform has a zeroed scale axis and
     *                    cannot be inverted; the returned params are unusable.
     */
    RockGpuParams makeRockGpuParams(const core::VoxelRockComponent& rock,
                                    const core::transform& xf,
                                    float voxelSize,
                                    bool* outSingular = nullptr);

    /**
     * @brief Resolves the authored sphere plus its transform into kernel
     *        parameters. The sphere's counterpart to makeRockGpuParams().
     *
     * Same inversion and the same row/column transposition trap; see that
     * function. The one addition is centreOffset, which is passed through to the
     * kernel in local space rather than folded into the matrix -- keeping it a
     * separate term is what lets the offset be edited without rebuilding the
     * affine, and matches how the component documents it.
     */
    SphereGpuParams makeSphereGpuParams(const core::VoxelSphereComponent& sphere,
                                        const core::transform& xf,
                                        float voxelSize,
                                        bool* outSingular = nullptr);

    /**
     * @brief Resolves the authored cave plus its transform into kernel
     *        parameters.
     *
     * Arithmetically identical to makeSphereGpuParams() -- the shapes are the
     * same ellipsoid -- and deliberately a separate function returning a
     * separate type, because the params it produces are consumed by a kernel
     * applying the OPPOSITE CSG operator. A shared conversion would make "does
     * this add or subtract" a property of which launch happened to receive the
     * struct. See caveContracts.h.
     */
    CaveGpuParams makeCaveGpuParams(const core::VoxelCaveComponent& cave,
                                    const core::transform& xf,
                                    float voxelSize,
                                    bool* outSingular = nullptr);

    /**
     * @brief Which SDF a placement evaluates.
     *
     * The registry below is deliberately shared across shapes rather than split
     * one-system-per-shape, and this tag is what makes that possible. The reason
     * is point 1b in the file header: restoring a chunk to bare terrain wipes
     * every modifier in it, so the restamp pass has to be able to re-apply ALL of
     * them. Two systems with two registries would each know only its own, and
     * dragging a rock through a sphere would erase the sphere (and the reverse) --
     * silently, and only in the chunks the two happened to share.
     *
     * TERRAIN IS NOT IN THIS ENUM ANY MORE, and its absence is the shape of the
     * hybrid rework. A Heightmap member used to sit here and voxelise a
     * heightfield into every macro-chunk of its footprint AABB -- 327,680 chunks
     * against a 32,768-page pool, so it only ever applied itself to whatever
     * happened to be resident. Terrain now lives on the 2D canvas
     * (terrainCanvas.h) and this registry holds only the things that genuinely
     * need three dimensions.
     */
    enum class ModifierShape : uint32_t {
        Rock      = 0,
        Sphere    = 1,

        /// The SUBTRACTIVE one, and the only member that removes density rather
        /// than adding it. Its presence in this registry is what keeps a cave
        /// alive across a neighbour's edit: the restore wipes the chunk back to
        /// the canvas surface, and the restamp pass has to re-cut the void or
        /// the cave silently fills in whenever a rock is dragged past it.
        ///
        /// ORDER MATTERS IN THE RESTAMP LOOP, and this being last in the enum is
        /// not what guarantees it -- see stampPlacementsInto(), which runs the
        /// additive shapes before the subtractive ones explicitly.
        Cave      = 2
    };

    class DensityCompositor;

    class RockModifierSystem {
    public:
        /// Told which chunks an edit rewrote, after the density has landed.
        using ChunksChangedFn = std::function<void(const std::vector<ChunkRef>&)>;

        bool initialize(CudaManager* cuda, SvoManager* svo, Voxelizer* voxelizer);
        void destroy();

        /**
         * @brief Subscribes to "these chunks' density just changed".
         *
         * PUSHED, NOT POLLED, and that is the whole point. The affected set is
         * scratch that the next edit overwrites, so an accessor would hand out
         * a reference with a lifetime of one edit and put the burden of reading
         * it at the right moment on every caller. A callback fires at the one
         * moment the answer is both complete and still true.
         *
         * Called with the SORTED-UNIQUE affected list once the restamp has been
         * issued, including the chunks the edit emptied -- a chunk that went to
         * air changed just as much as one that gained a rock, and a consumer
         * that missed it would keep drawing geometry for a chunk with no density
         * behind it.
         *
         * The callee must not touch the device: this fires inside the edit,
         * on the caller's thread, with the edit's stream still in flight.
         * VoxelBakePipeline::invalidate() is built for exactly this.
         */
        void setChunksChangedCallback(ChunksChangedFn fn) { m_onChunksChanged = std::move(fn); }

        /**
         * @brief Route density writes through the arena instead of allocating
         *        pages directly.
         *
         * NULL BY DEFAULT, and null keeps every byte of the old behaviour:
         * materialise() calls SvoManager::allocPage() and the whole world stays
         * resident. Passing one is migration step 3.
         *
         * IT IS A BRANCH, NOT AN ADDED CALL. allocPage() and the arena cannot
         * both own the page pool -- the arena reserves one page per slot at
         * startup and keeps it for life, so a second allocator would hand out
         * pages a slot already owns. See materialise().
         *
         * Edits acquire with ResidencyMode::Forced: an edit is synchronous and
         * cannot be deferred to the next tick the way a bake can.
         */
        /**
         * @brief The compositor, so an in-place repaint ends with the same three
         *        steps a fault-in does.
         *
         * ⚠️ WITHOUT IT, DELETING A LAYER'S PRIMITIVES LEAVES ITS CHUNKS AIR
         * UNTIL THEY HAPPEN TO BE EVICTED. applyCsgEdits() repaints resident
         * chunks in place and never touches the pager, so the compositor's
         * fault-in path cannot see them -- see
         * DensityCompositor::compositeLayers().
         *
         * Optional. Null is a world with no voxelized layers, where the CSG stack
         * is the whole answer and this pass has nothing to add.
         */
        void setCompositor(DensityCompositor* compositor) { m_compositor = compositor; }
        DensityCompositor* compositor() const { return m_compositor; }

        void setDensityPager(DensityPager* pager) { m_pager = pager; }
        DensityPager* densityPager() const { return m_pager; }

        /**
         * @brief Writes the rock identified by @p key at @p xf, moving it if it
         *        was already placed.
         *
         * Safe to call every frame while a gizmo or a slider is being dragged:
         * the work is proportional to the chunks the rock covers plus the rocks
         * that share them, not to the world.
         *
         * A singular transform (a zeroed scale axis) is treated as a removal
         * rather than an error -- the rock genuinely has no volume at that
         * transform, and leaving the previous placement behind would strand it
         * in the world while the gizmo says otherwise.
         *
         * @return false if nothing is in the world for this key afterwards (no
         *         CUDA, degenerate rock, or a rock that lies entirely outside
         *         the world grid). A world with no terrain is NOT a refusal --
         *         see restoreBaseField().
         */
        bool apply(RockKey key, const core::VoxelRockComponent& rock,
                   const core::transform& xf, CUstream stream);

        /**
         * @brief The same, for an analytic sphere.
         *
         * Shares the placement registry with the rock overload, so a sphere and
         * a rock in the same chunk survive each other's edits. Keys come from the
         * same UUID space, which is what lets remove() and clearAll() stay
         * shape-agnostic: a placement is removed by key, whatever shape it was.
         */
        bool apply(RockKey key, const core::VoxelSphereComponent& sphere,
                   const core::transform& xf, CUstream stream);

        /**
         * @brief The same, for a subtractive cave -- and the call that PROMOTES
         *        2.5D terrain to 3D voxels.
         *
         * Shares the placement registry with the two additive overloads, which
         * is not an optimisation but a correctness requirement: restoring a
         * chunk wipes every modifier in it, so a cave that were not in this
         * registry would be filled back in the first time a rock beside it was
         * dragged.
         *
         * The footprint it registers is a PROMOTION SET rather than a plain
         * overlap -- every chunk in it is materialised and seeded from the
         * terrain canvas before the void is cut, which is what gives the cave
         * ground to be a cave in. See collectCaveChunks() and restoreBaseField().
         *
         * @return false if nothing is in the world for this key afterwards: no
         *         CUDA, a degenerate transform, a cave entirely outside the
         *         world grid, or a promotion set too large to materialise.
         */
        bool apply(RockKey key, const core::VoxelCaveComponent& cave,
                   const core::transform& xf, CUstream stream);

        /**
         * @brief Removes one rock, restoring the terrain and any rock under it.
         *
         * The same path as apply() with this key's stamp step skipped.
         */
        bool remove(RockKey key, CUstream stream);

        /**
         * @brief Removes every placement. What closing or reloading a scene does.
         */
        bool clearAll(CUstream stream);

        /**
         * @brief Drops the placement registry WITHOUT restoring anything.
         *
         * The registry half of the world-wide wipe. Its only caller is
         * SimulationEngine::clearVoxelWorld(), which zeroes the density pools and
         * the page table itself; see the .cpp for why restoring first would be
         * both wasted and unsafe.
         *
         * After this the system holds no opinion about the world, so the next
         * apply() for any key is treated as a first placement -- which is exactly
         * what re-dispatching the scene's live components needs.
         */
        void forgetPlacements();

        /**
         * @brief Stamps every placement reaching into @p chunks, then rebuilds
         *        their mips, on a chunk list the CALLER has materialised and
         *        uploaded.
         *
         * The reusable half of an edit, for VoxelStreamer: a chunk that flies
         * into the streaming radius has to be filled with whatever the scene
         * says is there, which is exactly the question this loop already
         * answers when a neighbouring edit rebuilds a shared chunk.
         *
         * NEVER SYNCHRONISES, which is what makes it usable from a streaming
         * tick. Ordering, page materialisation and the upload of @p dChunkList
         * are all the caller's.
         *
         * @param dChunkList The device copy of @p chunkParams, IN THAT ORDER.
         * @param chunkParams Page indices already resolved. Host-side and
         *                   PARALLEL TO @p chunks: the AST evaluator compiles
         *                   chunk i's program from chunks[i] and runs it over
         *                   chunkParams[i]'s page, so a permutation between the
         *                   two writes each program into a neighbour's chunk.
         *                   This used to read the system's own m_chunkParams
         *                   member, which is the previous EDIT's list -- correct
         *                   for the edit path, arbitrary for the streamer.
         * @param chunks     Sorted-unique by macro index -- it is what the
         *                   placement overlap test reads.
         */
        /// @param withMips regenerate LOD1/LOD2 from the result. See
        ///        regenerateChunk()'s note: only the compositor passes false,
        ///        because only it has more to write on top.
        void stampPlacementsInto(CUdeviceptr dChunkList,
                                 const std::vector<RockChunkParams>& chunkParams,
                                 const std::vector<ChunkRef>& chunks, CUstream stream,
                                 bool withMips = true);

        /**
         * @brief Rebuilds ONE chunk's procedural density into a page the caller
         *        owns, on the caller's stream.
         *
         * ══ THE REGENERATOR. WHAT MAKES DISCARDING SAFE. ═══════════════════════
         *
         * DensityArena throws procedural density away on eviction rather than
         * spending bytes encoding what the scene already describes exactly
         * (WriteSource::Procedural). That is only safe because something can put
         * the chunk back, and this is that something --
         * `DensityPager::setRegenerator()` takes a std::function with exactly
         * this shape, and `allowsDiscard()` is *defined* as "one is installed".
         *
         * It is the same two steps an edit takes, over one chunk:
         *
         *     restore the base field  (the canvas, or air)
         *     stamp everything that reaches into it   (the AST, then placements)
         *
         * so re-running it reproduces exactly the voxels rebuildAndRestamp()
         * would have written -- which is precisely the claim the Procedural tag
         * makes.
         *
         * ⚠️ IT HAS ITS OWN SCRATCH, AND THAT IS NOT TIDINESS. This is called
         * from inside DensityPager::makeResident(), which the edit path calls
         * from inside materialise() -- which is itself inside
         * rebuildAndRestamp(), holding m_chunkParams and m_dChunkList for the
         * edit in progress. Reusing those here would rewrite the edit's own
         * chunk list mid-edit and stamp the world into the wrong pages.
         *
         * @param pageIndex the page to fill. ALREADY ZEROED by the pager, which
         *        is why the air branch of the base-field restore is a no-op
         *        here rather than a memset.
         *
         * @param withMips regenerate LOD1 and LOD2 from the result. TRUE for
         *        every caller that is finished with the page, and FALSE for
         *        exactly one: `DensityCompositor`, which has VoxelLayers still to
         *        blend on top and must not downsample an intermediate field. A
         *        chunk whose coarse LODs are a mip of the CSG-only result is
         *        correct up close and missing its layers at distance -- which
         *        reads as an LOD-selection bug and is not one.
         *
         * @return false if the system is not ready or the chunk is outside the
         *         grid; the page is then left empty, which is what the pager did
         *         before any regenerator existed.
         */
        bool regenerateChunk(int32_t cx, int32_t cy, int32_t cz,
                             uint32_t pageIndex, CUstream stream,
                             bool withMips = true);

        /// LOD0 -> LOD1 -> LOD2 for chunks the caller has finished writing.
        /// Public for `DensityCompositor`, which owns the tail of the chain that
        /// regenerateChunk() used to own all of; see the `withMips` note above.
        void regenerateMipsFor(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream) {
            regenerateMips(dChunkList, chunkCount, stream);
        }

        /**
         * @brief The subset of @p candidates that something would write to --
         *        or that something already HAS.
         *
         * Lets the streamer skip materialising a page for a chunk nothing would
         * write to. In a world built from modifiers most of space is empty, so
         * this is the difference between a page pool sized by the streaming
         * radius and one sized by the scene.
         *
         * ══ THE THIRD SOURCE, AND IT IS WHAT MAKES A VOXELIZED LAYER VISIBLE ══
         *
         * The first two sources -- the CSG tree's coverage and the legacy
         * placement registry -- both answer "does the SCENE describe this chunk".
         * That was the whole answer while the scene was the only source of
         * density, and it stopped being the whole answer the moment "Voxelize
         * Procedural Layer" shipped: that pass migrates a layer onto the codec's
         * rails and then DESTROYS its primitives.
         *
         * The consequence was not subtle. The desired set went empty, so the
         * streamer asked for nothing, so nothing faulted in, so nothing was
         * announced as meshable, so the geometry cache emptied -- with the
         * density sitting in the arena the whole time.
         *
         * So VOXEL LAYERS are asked as well, through the compositor. They are
         * scene objects with footprints, exactly as a CSG node is, which is why
         * this stays a question about the world rather than becoming a question
         * about what the pager happens to be holding.
         */
        std::vector<ChunkRef> chunksCoveredByPlacements(const std::vector<ChunkRef>& candidates) const;

        /// The single-rock entry points the runtime debug panel uses. Kept as
        /// wrappers rather than as a second code path so the panel and the
        /// editor cannot diverge in how an edit reaches the world.
        bool apply(const core::VoxelRockComponent& rock, const core::transform& xf,
                   CUstream stream) {
            return apply(kSingletonRockKey, rock, xf, stream);
        }
        bool clear(CUstream stream) { return remove(kSingletonRockKey, stream); }

        /// Chunks rebuilt by the last edit. Diagnostics for the debug panel.
        uint32_t lastChunkCount() const { return m_lastChunkCount; }

        /// Rocks currently in the world.
        uint32_t placementCount() const { return static_cast<uint32_t>(m_placements.size()); }

        /// True when @p key names a rock that is currently in the world.
        bool isPlaced(RockKey key) const { return findPlacement(key) != nullptr; }

        /**
         * @brief Re-derives the CSG tree from the scene registry.
         *
         * Call whenever the document may have changed -- once per frame is the
         * intended cadence, and is what the editor does. Cheap: three linear
         * passes over tens of nodes.
         *
         * Separate from apply() because the tree is not a per-modifier fact.
         * One rebuild covers every node in the scene, and the alternative --
         * re-deriving it inside each apply() -- would rebuild it once per
         * modifier per frame during a drag.
         */
        void setCsgTree(const entt::registry& registry, const CsgTreeContext& context) {
            m_csg.setTree(registry, context);
        }

        /// The tree as the dispatcher last saw it. Read by the editor for its
        /// statistics readout, and by nothing that writes.
        const CsgTree& csgTree() const { return m_csg.tree(); }

        /**
         * @brief Rebuilds every chunk the tree's outstanding edits touched.
         *
         * THE TRIGGER FOR THE AST PATH, and it exists because tree nodes are
         * deliberately not placements. The legacy path is driven by apply() --
         * the editor notices a component changed and dispatches that one
         * modifier. Nothing does that for a node, because a node is not
         * dispatched on its own: the whole expression is compiled per chunk.
         *
         * So the tree drives itself. CsgTree accumulates a dirty rect per node
         * that moved, changed shape, or was added, removed or restructured;
         * this turns those into a chunk list and rebuilds it, which is the same
         * restore-then-evaluate path an edit to a placement takes.
         *
         * Call once per frame, after setCsgTree(). Does nothing and costs a
         * vector check when nothing changed, which is the common case.
         *
         * @return Chunks rebuilt.
         */
        uint32_t applyCsgEdits(CUstream stream);

        /// Declares a world region's density stale so the next applyCsgEdits()
        /// repaints it. For a change no node made -- see CsgTree::markRegionDirty(),
        /// whose only caller is a VoxelLayer being unregistered.
        void markDensityDirty(const WorldBounds& region) { m_csg.tree().markRegionDirty(region); }

        /// What the last AST dispatch did -- launches issued, chunks skipped,
        /// distinct programs. The number that matters is `skipped`: it is the
        /// chunks that needed no launch at all.
        const CsgEvaluator::DispatchStats& csgStats() const { return m_csg.lastStats(); }

        /// True once the system can accept edits, which is as soon as CUDA and
        /// the SVO are up. Deliberately NOT a test for voxelised terrain: an
        /// empty world restores to air and is fully editable.
        bool isReady() const;

    private:
        /**
         * @brief One rock currently in the world, and where it reaches.
         *
         * The authored parameters are kept, not just the footprint, because a
         * rock has to be re-stamped whenever a neighbour's edit rebuilds a chunk
         * it shares -- and by then the caller that authored it is long gone.
         */
        struct Placement {
            RockKey                  key   = kSingletonRockKey;
            ModifierShape            shape = ModifierShape::Rock;

            /// Only the member matching `shape` is meaningful. Kept as two plain
            /// members rather than a union or a variant: both are small PODs,
            /// the registry holds tens of entries, and the restamp loop reads
            /// whichever one the tag names -- so the storage saved would buy
            /// nothing and cost the serialiser-free copyability this relies on.
            core::VoxelRockComponent      rock;
            core::VoxelSphereComponent    sphere;
            core::VoxelCaveComponent      cave;

            /**
             * @brief Position in the CSG stack, copied out of whichever
             *        component above is the authored one.
             *
             * Hoisted out of the components rather than read through the shape
             * tag at sort time, because the sort comparator runs O(n log n)
             * times per edit and a switch on `shape` inside it would be three
             * branches deep for a single integer. It is written once, where the
             * placement is built.
             */
            int32_t layerOrder = 0;

            core::transform          xf;

            /// Footprint at this placement, sorted-unique by macro index.
            std::vector<ChunkRef>    chunks;

            /**
             * @brief The promotion RANGE, for shapes whose footprint is a solid
             *        box of chunks rather than a scattered set.
             *
             * Empty for the additive shapes, which answer reaches() by merging
             * two sorted lists. Non-empty for a cave, whose footprint is by
             * construction an inclusive chunk range -- and a range answers
             * containment in six integer comparisons against each candidate
             * without touching `chunks` at all.
             *
             * `chunks` is still populated for a cave, because materialisation
             * needs the enumeration. The range is what makes the OVERLAP test
             * cheap, which is the one that runs per placement per rebuilt chunk
             * list -- the quadratic-ish inner loop of every edit in the scene.
             */
            ChunkBounds              promotion;

            /**
             * @brief Does this placement reach into any chunk in @p list?
             *
             * The one question the restamp loop and the streamer's candidate
             * filter both ask, and the hot one: it runs once per placement per
             * edit. Two implementations, chosen by whether this placement has a
             * range -- see `promotion`.
             */
            bool reaches(const std::vector<ChunkRef>& list) const;
        };

        /**
         * @brief The shape-independent half of apply(): diff the footprint
         *        against the previous placement, commit, rebuild and restamp.
         *
         * Both apply() overloads resolve their component into @p incoming --
         * shape tag, parameters, transform and new footprint -- and hand it here.
         * Everything after that point is identical between the two, and the
         * identical part is the part that must not be got subtly differently
         * twice: it is what makes a modifier movable without smearing.
         *
         * @param incoming Fully resolved placement. `chunks` empty means the
         *                 shape has left the world, which is a removal.
         * @return false if nothing is in the world for this key afterwards.
         */
        bool applyResolved(RockKey key, Placement&& incoming, CUstream stream);

        /// Grows the device chunk list to hold at least @p count entries.
        bool ensureCapacity(uint32_t count);

        /// Resolves pages for every chunk in @p chunks, allocating where the
        /// page table holds a state rather than an index. Fills @p outParams
        /// with kernel-ready entries; chunks that could not be materialised are
        /// dropped rather than passed through with a poison index.
        ///
        /// @return true if any page was newly allocated, which obliges the
        ///         caller to fence against the async stream -- see the call site.
        void releasePins();

        /// @param first     Index into @p chunks to start from. An edit larger
        ///                  than the arena is applied in several passes, and this
        ///                  is where the next one picks up -- see applyEditBatch().
        /// @param outParams The chunks that DID materialise, kernel-ready.
        /// @param outKept   The same chunks as refs, parallel to @p outParams.
        ///                  Not the same list as @p chunks: a chunk that could
        ///                  not be given a page is dropped from both, and
        ///                  everything downstream that pairs a program with a
        ///                  page needs the pair that survived rather than the
        ///                  one that was asked for. Before this existed the
        ///                  caller passed @p chunks alongside @p outParams, so a
        ///                  single failed chunk shifted every later entry by one
        ///                  and the AST evaluator refused the whole dispatch.
        /// @param outAllocatedPages true when the caller must fence against the
        ///                  async stream's page-clearing memsets. Always false
        ///                  under the pager, which memsets on the edit's own
        ///                  stream and therefore needs no fence at all.
        /// @return how many entries of @p chunks, starting at @p first, this
        ///         pass took responsibility for. Fewer than the rest of the list
        ///         means the arena filled up and the caller must come back for
        ///         the remainder AFTER releasing this batch's pins. ZERO means no
        ///         progress is possible, which is a caller bug rather than
        ///         pressure -- see the call site.
        size_t materialise(const std::vector<ChunkRef>& chunks, size_t first,
                           std::vector<RockChunkParams>& outParams,
                           std::vector<ChunkRef>& outKept,
                           bool& outAllocatedPages,
                           CUstream stream);

        /**
         * @brief Steps 1-4 of an edit, over as much of @p affected as fits.
         *
         * ══ WHY AN EDIT IS APPLIED IN PASSES AT ALL ═════════════════════════
         *
         * The arena is bounded and a brush is not. Until this existed, a single
         * edit whose footprint exceeded `slotCount` had its surplus chunks
         * DROPPED with a LOG_ERROR -- geometry the user drew that simply was not
         * there afterwards. Forced residency could not help: the chunks it would
         * have evicted to make room were the ones THIS edit had already pinned,
         * which is why the problem outlived three shifts of the pager being
         * otherwise complete.
         *
         * The fix is to stop pinning the whole edit at once. Each pass pins only
         * what it is about to write, issues the write, tells the arena, and drops
         * its pins -- at which point those chunks become ordinary eviction
         * candidates and the NEXT pass can take their slots. Nothing is lost when
         * that happens, and which of the two ways it is not lost is exactly what
         * the source tagging decides:
         *
         *   * procedural density is DISCARDED and rebuilt by the regenerator,
         *     which re-runs this same restore-and-stamp for that one chunk;
         *   * an edited chunk is ENCODED first, synchronously, by
         *     flushDirtyForSpace() inside the forced acquire.
         *
         * So an edit covering ten times the arena costs ten passes and some
         * repeated launches, and produces the identical world.
         *
         * ⚠️ THE PASSES ARE ONLY EQUIVALENT TO ONE BIG EDIT BECAUSE EVERY STEP IS
         * PER-CHUNK. restoreBaseField() rebuilds each chunk from the substrate
         * and the canvas independently, and stampPlacementsInto() dispatches each
         * placement over whatever list it is given, rejecting voxels outside that
         * placement's reach. Neither reads a neighbour. If a step is ever added
         * that does -- a blur, a flood fill, anything with a halo -- this
         * decomposition stops being sound and the batching has to bound itself by
         * that step's footprint instead.
         *
         * @param outConsumed entries of @p affected this pass handled.
         * @return false if the pass failed outright (a base-field restore that
         *         could not run), which aborts the whole edit rather than leaving
         *         it half applied.
         */
        bool applyEditBatch(const std::vector<ChunkRef>& affected, size_t first,
                            size_t& outConsumed, CUstream stream);

        /// Waits out the page-clearing memsets allocPage() issues on the async
        /// stream, so they cannot land on top of this edit. No-op when nothing
        /// was allocated.
        void fenceAgainstPageClears(bool pagesAllocated);

        /// LOD0 -> LOD1 -> LOD2 box filter over an already-uploaded chunk list.
        void regenerateMips(CUdeviceptr dChunkList, uint32_t chunkCount, CUstream stream);

        /**
         * @brief Restores the already-uploaded chunk list to the world's base
         *        field: the heightmap surface where one was voxelised, and air
         *        where none was.
         *
         * The second branch is what makes an empty world editable. Everything
         * here is destructive with no layer stack, so "take a modifier back out"
         * can only mean "rewrite the chunk from something that is not a
         * modifier" -- and until this existed the only such something was a
         * terrain surface. A world with no heightmap therefore had no way to
         * express the removal, and every write path refused rather than leave a
         * chunk half-edited.
         *
         * LOD0 only in both branches; regenerateMips() follows.
         *
         * @param chunkCount Entries already uploaded to m_dChunkList, and the
         *                   size of m_chunkParams -- the two must agree, which
         *                   rebuildAndRestamp() guarantees by uploading one from
         *                   the other immediately before calling this.
         */
        bool restoreBaseField(uint32_t chunkCount, CUstream stream);

        /**
         * @brief Restores @p affected to bare terrain, then re-stamps every rock
         *        that reaches into it.
         *
         * The whole write path; apply() and remove() differ only in which
         * placements exist by the time they call this. Callers must have updated
         * m_placements first -- a rock that is meant to end up in the world has
         * to be in the registry before this runs, or it will not be stamped.
         */
        bool rebuildAndRestamp(const std::vector<ChunkRef>& affected, CUstream stream);

        /**
         * @brief Returns to the pool every chunk in @p affected that no
         *        placement occupies any more.
         *
         * The reclamation half of an edit, and it is about far more than memory.
         * A page with storage behind it is RESIDENT in the page table, and
         * VoxelRenderManager::refreshCandidateChunks() treats every resident
         * page as one that must be visited by the meshing pre-pass -- it cannot
         * know the page is empty without reading it. So before this existed,
         * every chunk a modifier had ever been dragged through went on costing a
         * thread block per frame for the rest of the session, to rediscover that
         * there is nothing in it.
         *
         * Only runs in a world with no terrain, where "no placement covers this
         * chunk" is a proof that the chunk is air; see the .cpp.
         */
        void releaseEmptiedChunks(const std::vector<ChunkRef>& affected, CUstream stream);

        Placement*       findPlacement(RockKey key);
        const Placement* findPlacement(RockKey key) const;

        /// Drops @p key from the registry. False when it was not there.
        bool erasePlacement(RockKey key);

        /// True when two sorted-unique chunk lists share a macro index. A linear
        /// merge rather than a set intersection: both sides are already ordered
        /// by macroIdx, and this runs once per placement per edit.
        static bool overlaps(const std::vector<ChunkRef>& a, const std::vector<ChunkRef>& b);

        CudaManager* m_cuda      = nullptr;
        SvoManager*  m_svo       = nullptr;
        Voxelizer*   m_voxelizer = nullptr;

        /// Every rock in the world. A vector rather than a map: a scene holds
        /// tens of these, every edit walks the whole list anyway to find the
        /// overlaps, and contiguous storage is what that walk wants.
        std::vector<Placement> m_placements;

        // Scratch, reused across edits so dragging a gizmo does not allocate.
        std::vector<ChunkRef>        m_current;
        std::vector<ChunkRef>        m_affected;

        /// See setChunksChangedCallback(). Empty by default, so nothing about
        /// the edit path changes for a caller that does not subscribe.
        ChunksChangedFn              m_onChunksChanged;

        /// Optional. See setDensityPager().
        DensityPager* m_pager = nullptr;
        DensityCompositor*  m_compositor = nullptr;

        /// Chunks this edit has pinned in the arena, released by
        /// rebuildAndRestamp's scope guard on every path out.
        std::vector<ChunkRef> m_pinned;
        std::vector<RockChunkParams> m_chunkParams;

        /// The refs matching m_chunkParams entry for entry. See materialise().
        std::vector<ChunkRef> m_chunkRefs;

        // ------------------------------------------------------------------
        // THE REGENERATOR'S OWN SCRATCH, separate from the edit path's.
        //
        // regenerateChunk() runs INSIDE materialise(), which runs inside an
        // edit that is holding m_chunkParams / m_dChunkList for its own chunk
        // list. One buffer for both would have a page fault-in rewrite the
        // edit's list from under it. One chunk, so one entry each.
        // ------------------------------------------------------------------
        std::vector<RockChunkParams> m_regenParams;
        std::vector<ChunkRef>        m_regenChunks;
        CUdeviceptr                  m_dRegenChunk = 0;

        /// Chunks the CSG tree's layers can write into, sorted-unique by macro
        /// index. Rebuilt per reclamation pass; a member so the allocation is
        /// reused across a drag. See releaseEmptiedChunks(), which is the reason
        /// it exists.
        std::vector<ChunkRef>        m_treeCoverage;

        // ------------------------------------------------------------------
        // THE AST HALF OF THE DISPATCHER.
        //
        // Owns the CSG tree's derived state and the per-chunk program cache,
        // and issues the single-pass evaluation that replaces the N-launch
        // stamping loop. It sits BESIDE the placement registry rather than
        // inside it because the two answer different questions: the registry
        // says which chunks an edit touches, and this says what to write into
        // them.
        // ------------------------------------------------------------------
        CsgEvaluator m_csg;

        /// Indices into m_placements, sorted into CSG evaluation order. A member
        /// rather than a local so the allocation is reused across edits -- this
        /// is rebuilt on every stamp, including every streaming tick.
        std::vector<size_t>          m_stackOrder;

        /// Chunks rebuilt by the last edit, for the debug readout.
        uint32_t m_lastChunkCount = 0;

        CUdeviceptr m_dChunkList = 0;
        uint32_t    m_capacity   = 0;
    };

} // namespace compute::svo
