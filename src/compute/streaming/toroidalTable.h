#pragma once

#include <cstdint>
#include <vector>

namespace compute::streaming {
    inline constexpr uint32_t kInvalidToroidalSlot = 0xFFFFFFFFu;

    // 21 bits an axis, biased so a cell left of the world still packs. One bit is spent on
    // "occupied", which is what makes 0 an unambiguous empty slot -- a table that started
    // life zeroed is empty by construction rather than by a second parallel array.
    inline constexpr int32_t  kToroidalCellBias = 1 << 20;
    inline constexpr uint64_t kToroidalAxisMask = (1ull << 21) - 1ull;

    inline constexpr uint64_t toroidalCellKey(int32_t x, int32_t y, int32_t z) {
        return 1ull
             | ((uint64_t(uint32_t(x + kToroidalCellBias)) & kToroidalAxisMask) << 1)
             | ((uint64_t(uint32_t(y + kToroidalCellBias)) & kToroidalAxisMask) << 22)
             | ((uint64_t(uint32_t(z + kToroidalCellBias)) & kToroidalAxisMask) << 43);
    }

    // A 3D RING BUFFER, WHICH IS AN ADDRESSING SCHEME AND NOT A CACHE POLICY.
    //
    // A slot's address is `cell mod dim` on each axis -- so a lookup is three modulos and
    // one compare, with no map, no hash and no LRU list. The window is moved by changing
    // the ORIGIN, never by moving bytes: a camera step of one cell along +x leaves every
    // slot exactly where it was and changes which cell one plane of them is supposed to
    // hold. That plane is then the "dirty zone", and filling it is the whole of streaming.
    //
    // WHY THE OCCUPANT IS RECORDED PER SLOT. `cell mod dim` is total -- every cell in the
    // world maps to some slot, including cells the window has never covered -- so the slot
    // index alone cannot say whether what is in there is the cell that was asked for. The
    // occupant key is what makes a stale hit structurally impossible rather than merely
    // unlikely: after a shift, a slot still holding an out-of-window cell fails covers()
    // and is dropped, and one holding an in-window cell was already correct.
    class ToroidalTable {
    public:
        bool initialize(uint32_t dimX, uint32_t dimY, uint32_t dimZ) {
            if (dimX == 0 || dimY == 0 || dimZ == 0) return false;

            m_dim[0] = dimX; m_dim[1] = dimY; m_dim[2] = dimZ;
            m_slots  = dimX * dimY * dimZ;

            m_occupant.assign(m_slots, 0ull);
            m_origin[0] = m_origin[1] = m_origin[2] = 0;
            m_filled = 0;
            return true;
        }

        bool isValid() const { return m_slots != 0; }

        uint32_t dimX() const { return m_dim[0]; }
        uint32_t dimY() const { return m_dim[1]; }
        uint32_t dimZ() const { return m_dim[2]; }
        uint32_t slotCount() const { return m_slots; }
        uint32_t filled() const { return m_filled; }

        int32_t originX() const { return m_origin[0]; }
        int32_t originY() const { return m_origin[1]; }
        int32_t originZ() const { return m_origin[2]; }

        bool covers(int32_t x, int32_t y, int32_t z) const {
            return x >= m_origin[0] && x < m_origin[0] + (int32_t)m_dim[0]
                && y >= m_origin[1] && y < m_origin[1] + (int32_t)m_dim[1]
                && z >= m_origin[2] && z < m_origin[2] + (int32_t)m_dim[2];
        }

        // The slot a cell WOULD live in. Total over the whole world on purpose: the caller
        // that needs "is this cell in the window" asks covers(), and the caller that needs
        // "is the right thing in there" asks find().
        uint32_t slotOf(int32_t x, int32_t y, int32_t z) const {
            if (!isValid()) return kInvalidToroidalSlot;
            const uint32_t wx = wrap(x, m_dim[0]);
            const uint32_t wy = wrap(y, m_dim[1]);
            const uint32_t wz = wrap(z, m_dim[2]);
            return wy * (m_dim[0] * m_dim[2]) + wz * m_dim[0] + wx;
        }

        // THE O(1) LOOKUP THE WHOLE SCHEME EXISTS FOR. Three modulos, one load, one
        // compare. kInvalidToroidalSlot means "not resident", which for a pager is a hole
        // and never a reason to go and fetch something inline.
        uint32_t find(int32_t x, int32_t y, int32_t z) const {
            if (!covers(x, y, z)) return kInvalidToroidalSlot;
            const uint32_t slot = slotOf(x, y, z);
            return m_occupant[slot] == toroidalCellKey(x, y, z) ? slot : kInvalidToroidalSlot;
        }

        bool holds(int32_t x, int32_t y, int32_t z) const {
            return find(x, y, z) != kInvalidToroidalSlot;
        }

        // Claim the slot for this cell. Returns the slot, and reports through outEvicted
        // whatever cell was in there -- the caller may own resources keyed by it.
        uint32_t bind(int32_t x, int32_t y, int32_t z, uint64_t* outEvicted = nullptr) {
            if (outEvicted) *outEvicted = 0ull;
            if (!covers(x, y, z)) return kInvalidToroidalSlot;

            const uint32_t slot = slotOf(x, y, z);
            const uint64_t was  = m_occupant[slot];
            if (outEvicted) *outEvicted = was;

            if (was == 0ull) ++m_filled;
            m_occupant[slot] = toroidalCellKey(x, y, z);
            return slot;
        }

        bool unbind(int32_t x, int32_t y, int32_t z) {
            const uint32_t slot = find(x, y, z);
            if (slot == kInvalidToroidalSlot) return false;
            m_occupant[slot] = 0ull;
            --m_filled;
            return true;
        }

        uint64_t occupantOf(uint32_t slot) const {
            return slot < m_slots ? m_occupant[slot] : 0ull;
        }

        // MOVE THE WINDOW. Nothing is copied and nothing is shifted; the slots that no
        // longer cover a cell inside the window are dropped, and each one is reported so
        // the owner can release whatever it had bound there.
        //
        // Exact rather than plane-wise: a slot is stale exactly when the cell it holds
        // falls outside the new window, which is one compare and cannot get a diagonal
        // step wrong the way three independent slab computations can.
        template <class OnEvicted>
        uint32_t setOrigin(int32_t ox, int32_t oy, int32_t oz, OnEvicted&& onEvicted) {
            if (!isValid()) return 0;
            if (ox == m_origin[0] && oy == m_origin[1] && oz == m_origin[2]) return 0;

            m_origin[0] = ox; m_origin[1] = oy; m_origin[2] = oz;

            uint32_t dropped = 0;
            for (uint32_t slot = 0; slot < m_slots; ++slot) {
                const uint64_t key = m_occupant[slot];
                if (key == 0ull) continue;

                int32_t cx = 0, cy = 0, cz = 0;
                unpack(key, cx, cy, cz);
                if (covers(cx, cy, cz)) continue;

                m_occupant[slot] = 0ull;
                --m_filled;
                ++dropped;
                onEvicted(slot, key, cx, cy, cz);
            }
            return dropped;
        }

        uint32_t setOrigin(int32_t ox, int32_t oy, int32_t oz) {
            return setOrigin(ox, oy, oz, [](uint32_t, uint64_t, int32_t, int32_t, int32_t) {});
        }

        // THE DIRTY ZONE: every cell the window covers that nothing has filled. This is the
        // streaming work list, and it is enumerated from the table rather than remembered
        // from the shift, so a fill that failed last tick is naturally retried this one.
        template <class OnHole>
        uint32_t forEachHole(OnHole&& onHole) const {
            if (!isValid()) return 0;

            uint32_t holes = 0;
            for (uint32_t ly = 0; ly < m_dim[1]; ++ly) {
                for (uint32_t lz = 0; lz < m_dim[2]; ++lz) {
                    for (uint32_t lx = 0; lx < m_dim[0]; ++lx) {
                        const int32_t cx = m_origin[0] + (int32_t)lx;
                        const int32_t cy = m_origin[1] + (int32_t)ly;
                        const int32_t cz = m_origin[2] + (int32_t)lz;

                        const uint32_t slot = slotOf(cx, cy, cz);
                        if (m_occupant[slot] == toroidalCellKey(cx, cy, cz)) continue;

                        ++holes;
                        onHole(slot, cx, cy, cz);
                    }
                }
            }
            return holes;
        }

        template <class OnCell>
        void forEachOccupied(OnCell&& onCell) const {
            for (uint32_t slot = 0; slot < m_slots; ++slot) {
                const uint64_t key = m_occupant[slot];
                if (key == 0ull) continue;

                int32_t cx = 0, cy = 0, cz = 0;
                unpack(key, cx, cy, cz);
                onCell(slot, key, cx, cy, cz);
            }
        }

        void clear() {
            m_occupant.assign(m_slots, 0ull);
            m_filled = 0;
        }

        static void unpack(uint64_t key, int32_t& x, int32_t& y, int32_t& z) {
            x = (int32_t)((key >> 1)  & kToroidalAxisMask) - kToroidalCellBias;
            y = (int32_t)((key >> 22) & kToroidalAxisMask) - kToroidalCellBias;
            z = (int32_t)((key >> 43) & kToroidalAxisMask) - kToroidalCellBias;
        }

    private:
        static uint32_t wrap(int32_t v, uint32_t dim) {
            const int32_t d = (int32_t)dim;
            const int32_t m = v % d;
            return (uint32_t)(m < 0 ? m + d : m);
        }

        uint32_t m_dim[3] = { 0, 0, 0 };
        uint32_t m_slots  = 0;
        int32_t  m_origin[3] = { 0, 0, 0 };
        uint32_t m_filled = 0;

        std::vector<uint64_t> m_occupant;
    };

}
