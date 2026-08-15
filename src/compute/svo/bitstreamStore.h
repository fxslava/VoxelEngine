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

        /// @return nullptr when nothing is stored for @p macroIdx. See the file
        ///         header: null is a statement about the world, not about the
        ///         store's mood, and the pager cannot tell the two apart.
        virtual const std::vector<uint8_t>* get(uint32_t macroIdx) const = 0;

        virtual bool has(uint32_t macroIdx) const = 0;
        virtual size_t totalBytes() const = 0;
        virtual void clear() = 0;
    };

} // namespace compute::svo
