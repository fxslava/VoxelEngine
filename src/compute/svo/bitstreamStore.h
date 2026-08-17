/**
 * @file bitstreamStore.h
 * @brief Where a chunk's compressed density lives while it is not resident.
 *
 * Split out of densityPager.h so that an implementation can be written against
 * the interface alone. The pager reaches CUDA, the SVO and the codec; a store
 * built over the packet tiers needs none of those, and the whole discipline in
 * compute::streaming is that the part which is PROVABLE stays separable from
 * the part that needs a device.
 *
 * The contract is deliberately tiny and deliberately synchronous, and both are
 * worth stating because a store that has to go and fetch something cannot
 * express that here:
 *
 *   put()  is called from DensityPager::pollEncode(), with the encoder's
 *          payload already in host memory. It must not block.
 *   get()  is called from DensityPager::decodeInto(), which uploads the bytes
 *          and issues a decode on the spot. **Returning null means "this chunk
 *          was never encoded"**, and the pager acts on that: the page is
 *          cleared, or handed to the regenerator. There is no "ask again next
 *          tick" answer, so a store that can lose sight of bytes it holds will
 *          silently turn a sculpted chunk back into procedural terrain.
 *
 * That last sentence is the whole reason WaterfallBitstreamStore pins.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace compute::svo {

    /**
     * @brief Whether a stored bitstream may be FORGOTTEN, and it is the only
     *        thing that makes a bounded store safe.
     *
     * ══ THE ASYMMETRY IS THE WHOLE POINT ════════════════════════════════════
     *
     * Read the file header again: `get()` returning null means "this chunk was
     * never encoded", and the pager acts on that by clearing the page or handing
     * it to the regenerator. A store that can lose sight of bytes it holds is
     * therefore only safe for chunks the regenerator can rebuild -- and for
     * those it is not merely safe, it is the correct design: the bytes are a
     * CACHE of an answer the scene file already contains exactly, so dropping
     * one costs a CSG re-evaluation and nothing else.
     *
     * For a sculpted chunk the same null is destroyed work (§0.1: the bitstream
     * IS the save format). Same interface, same call, opposite consequence --
     * which is why the class travels with the bytes rather than being a property
     * of the store.
     *
     * ⚠️ Durable is the DEFAULT, and the polarity matches markWritten()'s for
     * the same reason: a caller that forgets pays bytes it did not have to,
     * which is recoverable, while the other default silently drops a brush
     * stroke, which is not.
     */
    enum class BitstreamClass : uint8_t {
        /// Reproducible from the scene. The L2 warm cache: kept while there is
        /// room, dropped when there is not, and re-derived either way.
        ///
        /// ⚠️ NO PRODUCER AS OF SHIFT 22, and that is a policy outcome rather
        /// than an oversight. The hybrid rule (densityArena.h) stopped banking
        /// procedural density outright, because §0.12.10 measured it returning 7
        /// decodes out of 7,669 recoveries -- so nothing now files bytes that may
        /// be forgotten. The class and the arena's eviction path behind it are
        /// KEPT, deliberately: they are what bounds the tier, they are proved by
        /// their own tests, and the day something banks a derivable byte again
        /// this is the difference between a cache and a leak. Deleting the bound
        /// and rediscovering the need for it is the more expensive mistake.
        Warm = 0,

        /// Irreproducible, and the SAVE FORMAT. Never dropped to make room for
        /// anything, and written through to disk by the durable tier.
        Durable,

        /// Irreproducible, and NOT the save format: an explicitly voxelized
        /// layer's density, whose CSG primitives have been destroyed.
        ///
        /// ══ WHY THIS IS NOT SIMPLY `Durable` ═══════════════════════════════
        ///
        /// The two agree on the thing that matters -- neither may EVER be
        /// forgotten, because nothing anywhere can rebuild them -- and they
        /// disagree on where the bytes go, which is the only reason a class
        /// exists at all:
        ///
        ///   Durable     a brush stroke. Bytes belong in the save file, are
        ///               written per chunk, and are pinned by the waterfall.
        ///   Voxelized   a voxelized layer. Bytes belong in the L2 sector cache,
        ///               arrive 64 chunks at a time, and are addressed by SECTOR
        ///               at every cascade (sectorSpace.h).
        ///
        /// Routing a voxelized layer to the durable tier would pin one waterfall
        /// packet per chunk of the layer and write the whole thing through to
        /// disk on the save path -- which is the §0.4.2 failure (a save that
        /// grows with how far the user flew) arriving by the one route §0.4.2
        /// did not cover: density that is genuinely irreproducible AND genuinely
        /// bulk.
        Voxelized,
    };

    const char* toString(BitstreamClass cls);

    /**
     * @brief Where encoded chunks live between eviction and the next decode.
     *
     * The seam the placeholder store is swapped out through. A real
     * implementation forwards to the packet hierarchy; the one in densityPager.h
     * keeps a vector per chunk, which is fine for a few hundred and wrong for a
     * world.
     */
    class IBitstreamStore {
    public:
        virtual ~IBitstreamStore() = default;

        /// Stores (or replaces) @p macroIdx's compressed container.
        virtual void put(uint32_t macroIdx, const uint8_t* data, size_t bytes) = 0;

        /**
         * @brief put(), saying whether these bytes may later be forgotten.
         *
         * Non-pure and defaulted to the three-argument form ON PURPOSE. A store
         * that cannot forget anything -- HostBitstreamStore, and the waterfall,
         * which pins every packet it writes into -- already satisfies the
         * stronger contract for both classes, so it needs no code to serve this
         * and gains nothing by being edited. Only a BOUNDED store has a decision
         * to make here, and only that store overrides.
         *
         * ⚠️ Ignoring the class is therefore always SAFE and never free: it
         * costs the bytes of every procedural chunk the pager ever banks, held
         * for the session. That is the trade the default makes, and it is the
         * one HostBitstreamStore was already making before this existed.
         */
        virtual void put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                         BitstreamClass cls) {
            (void)cls;
            put(macroIdx, data, bytes);
        }

        /// @return nullptr when nothing is stored for @p macroIdx. See the file
        ///         header: null is a statement about the world, not about the
        ///         store's mood, and the pager cannot tell the two apart.
        virtual const std::vector<uint8_t>* get(uint32_t macroIdx) const = 0;

        virtual bool has(uint32_t macroIdx) const = 0;
        virtual size_t totalBytes() const = 0;
        virtual void clear() = 0;
    };

} // namespace compute::svo
