#include "compute/svo/bitstreamArena.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/svo/sectorSpace.h"
#include "core/logger.h"

#include <algorithm>
#include <cstring>

namespace compute::svo {

// The top class has to hold a chunk that does not compress at all, or the arena
// would refuse exactly the containers a pathological region produces -- and
// refuse them at the point where the alternative is a CSG re-evaluation, i.e.
// where the cache is most wanted. Checked here rather than trusted, because both
// halves of it live in other files.
static_assert(kBitstreamMaxBlockBytes >=
                  kVoxelBitstreamHeaderSize + kVoxelTOCEntrySize + 2u * 32768u,
              "The largest size class must hold the codec's worst case for one chunk.");

// The top size class is sized by the SECTOR now, not by the chunk. Asserted here
// rather than in the header so that bitstreamArena.h keeps its one include: same
// arrangement packetSpace.cpp uses to assert against the SVO.
static_assert(kBitstreamMaxBlockBytes >=
                  kVoxelBitstreamHeaderSize
                  + kPagesPerSector * kVoxelTOCEntrySize
                  + kPagesPerSector * 2u * 32768u,
              "The largest size class must hold the codec's worst case for a FULL SECTOR. "
              "A sector that does not fit is refused, and a refused voxelized sector is "
              "density nothing can rebuild.");

const char* toString(BitstreamClass cls) {
    switch (cls) {
        case BitstreamClass::Warm:      return "Warm";
        case BitstreamClass::Durable:   return "Durable";
        case BitstreamClass::Voxelized: return "Voxelized";
    }
    return "?";
}

// ── Sizing ──────────────────────────────────────────────────────────────────

size_t BitstreamArena::blockBytesFor(uint32_t sizeClass) {
    return sizeClass < kBitstreamSizeClasses
             ? (kBitstreamMinBlockBytes << sizeClass)
             : 0;
}

uint32_t BitstreamArena::sizeClassFor(size_t bytes) {
    if (bytes == 0) return UINT32_MAX;
    for (uint32_t c = 0; c < kBitstreamSizeClasses; ++c) {
        if (bytes <= blockBytesFor(c)) return c;
    }
    return UINT32_MAX;
}

// ── Lifecycle ───────────────────────────────────────────────────────────────

void BitstreamArena::initialize(const BitstreamArenaConfig& config) {
    m_config = config;

    // ⚠️ THE SEGMENT IS NOT FLOORED AT THE LARGEST BLOCK, AND IT USED TO BE.
    //
    // That floor was harmless while the top class was 128 KiB -- it raised a
    // 256 KiB segment to 256 KiB. The top class is now 8 MiB, because an entry is
    // a 64-chunk SECTOR rather than one chunk (see the header), and the floor
    // would have made EVERY class allocate 8 MiB segments: a single 512-byte entry
    // would reserve 8 MiB, and the retained-free-block waste the header bounds at
    // a few MiB would become 120.
    //
    // It was never needed. `blocksPerSegment` below already clamps to 1 for a
    // class whose block exceeds a segment, and growClass() sizes the allocation as
    // `blocksPerSegment * blockBytes` -- so a large class allocates exactly one
    // block and the segment granularity only ever governs the small ones, which is
    // what it is for.
    if (m_config.segmentBytes < kBitstreamMinBlockBytes) {
        m_config.segmentBytes = kBitstreamMinBlockBytes;
    }
    if (m_config.budgetBytes < m_config.segmentBytes) {
        LOG_WARN("[BitstreamArena] budget {} B is below one segment ({} B); raising it. "
                 "Anything smaller cannot hold the codec's worst case without reporting "
                 "an overrun for it.", m_config.budgetBytes, m_config.segmentBytes);
        m_config.budgetBytes = m_config.segmentBytes;
    }

    // clear()+resize() rather than assign(): a SizeClass owns unique_ptrs and so
    // is move-only, which assign()'s copy would need and resize()'s default
    // construction does not.
    m_classes.clear();
    m_classes.resize(kBitstreamSizeClasses);
    for (uint32_t c = 0; c < kBitstreamSizeClasses; ++c) {
        SizeClass& sc = m_classes[c];
        sc.blockBytes = blockBytesFor(c);

        // A class whose block is larger than a segment gets one block per
        // segment. Not a special case: a 128 KiB container is rare enough that a
        // dedicated allocation is the right answer for it.
        const size_t per = m_config.segmentBytes / sc.blockBytes;
        sc.blocksPerSegment = static_cast<uint32_t>(per > 0 ? per : 1);
    }

    m_entries.clear();
    m_lruHead = m_lruTail = kNoChunk;
    m_counters = BitstreamArenaStats{};
    m_view.clear();

    LOG_INFO("[BitstreamArena] Ready: {:.1f} MiB budget, {} size classes "
             "({} B .. {} B), {:.0f} KiB segments.",
             m_config.budgetBytes / (1024.0 * 1024.0), kBitstreamSizeClasses,
             kBitstreamMinBlockBytes, kBitstreamMaxBlockBytes,
             m_config.segmentBytes / 1024.0);
}

void BitstreamArena::shutdown() {
    m_classes.clear();
    m_entries.clear();
    m_lruHead = m_lruTail = kNoChunk;
    m_counters = BitstreamArenaStats{};

    // Shrink rather than clear: the view buffer is up to 128 KiB and holding it
    // past teardown is the kind of retention this class exists to not do.
    m_view.clear();
    m_view.shrink_to_fit();
}

void BitstreamArena::clear() {
    // The SEGMENTS stay -- see the header. Every block goes back to its class's
    // free list, which is a rebuild of the free list rather than a walk of the
    // entries, because after this there are no entries.
    for (SizeClass& sc : m_classes) {
        sc.freeBlocks.clear();
        sc.freeBlocks.reserve(sc.blocksTotal);
        for (uint32_t b = sc.blocksTotal; b-- > 0; ) sc.freeBlocks.push_back(b);
    }

    m_entries.clear();
    m_lruHead = m_lruTail = kNoChunk;

    m_counters.entries = m_counters.warmEntries = m_counters.durableEntries = 0;
    m_counters.voxelizedEntries = 0;
    m_counters.storedBytes = 0;
    m_counters.heldBytes = 0;
}

// ── The pool ────────────────────────────────────────────────────────────────

uint8_t* BitstreamArena::blockPtr(const SizeClass& sc, uint32_t block) const {
    const uint32_t segment = block / sc.blocksPerSegment;
    const uint32_t within  = block % sc.blocksPerSegment;
    return sc.segments[segment]->bytes.data() + (size_t)within * sc.blockBytes;
}

void BitstreamArena::growClass(uint32_t sizeClass) {
    SizeClass& sc = m_classes[sizeClass];
    const size_t segBytes = (size_t)sc.blocksPerSegment * sc.blockBytes;

    auto segment = std::make_unique<Segment>();
    segment->bytes.resize(segBytes);
    sc.segments.push_back(std::move(segment));

    const uint32_t first = sc.blocksTotal;
    sc.blocksTotal += sc.blocksPerSegment;

    // Reverse, so popping the stack hands out the low block ids first. Purely so
    // that a log line and a test read as the obvious thing; the blocks are
    // interchangeable.
    for (uint32_t b = sc.blocksTotal; b-- > first; ) sc.freeBlocks.push_back(b);

    m_counters.pooledBytes += segBytes;
}

uint32_t BitstreamArena::allocBlock(uint32_t sizeClass) {
    SizeClass& sc = m_classes[sizeClass];

    // 1. A free block of this class costs nothing and changes no total.
    if (!sc.freeBlocks.empty()) {
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    const size_t segBytes = (size_t)sc.blocksPerSegment * sc.blockBytes;

    // 2. Room in the budget to grow.
    if (m_counters.pooledBytes + segBytes <= m_config.budgetBytes) {
        growClass(sizeClass);
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    // ======================================================================
    // 3. NO ROOM. DROP WARM ENTRIES UNTIL THIS CLASS HAS A BLOCK.
    //
    // Note what is being waited for: a free block IN THIS CLASS, not merely
    // bytes. Evicting a 64 KiB entry does not help a 1 KiB put, because a
    // released block returns to its own class's free list and the pool does not
    // shrink (the header states this as the retained-free-block cost). So the
    // loop keeps dropping until either this class frees one of its own or there
    // is nothing warm left to drop.
    //
    // That converges: every eviction removes one warm entry, so the loop is
    // bounded by the entry count, and each one either frees a block here or
    // brings the arena closer to holding nothing but Durable entries -- which is
    // case 4 and terminates.
    // ======================================================================
    while (sc.freeBlocks.empty() && evictColdestWarm()) {
        // evictColdestWarm() releases into whichever class the victim belonged
        // to; the loop condition is what checks whether it was this one.
    }
    if (!sc.freeBlocks.empty()) {
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    // ======================================================================
    // 4. THE BUDGET LOSES TO THE ONE RULE.
    //
    // Every entry left is Durable, which the arena is not allowed to drop --
    // those bytes are somebody's save file (bitstreamStore.h). So the pool grows
    // past its budget and says so, which is the same choice DensityArena makes
    // when it refuses a dirty edited victim: degrade the resource guarantee,
    // never the data one.
    //
    // Counted per overrun rather than logged per overrun: a caller filing
    // durable bytes here in a loop would otherwise produce a log line per chunk,
    // and the number is what tells you it is happening.
    // ======================================================================
    ++m_counters.budgetOverruns;
    growClass(sizeClass);

    const uint32_t block = sc.freeBlocks.back();
    sc.freeBlocks.pop_back();
    return block;
}

void BitstreamArena::releaseBlock(uint32_t sizeClass, uint32_t block) {
    m_classes[sizeClass].freeBlocks.push_back(block);
}

// ── The warm LRU ────────────────────────────────────────────────────────────

// ⚠️ find() AND NOT operator[], in all three of these. The links are macro
// indices and the map is keyed by macro index, so `m_entries[e.lruPrev]` reads as
// the obvious thing and DEFAULT-CONSTRUCTS AN ENTRY when the link is stale --
// silently adding a phantom chunk with no block, which every counter then
// disagrees about and validate() reports as drift somewhere else entirely.
void BitstreamArena::lruUnlink(uint32_t macroIdx, Entry& e) {
    if (e.lruPrev != kNoChunk) {
        const auto prev = m_entries.find(e.lruPrev);
        if (prev != m_entries.end()) prev->second.lruNext = e.lruNext;
    } else if (m_lruHead == macroIdx) {
        m_lruHead = e.lruNext;
    }

    if (e.lruNext != kNoChunk) {
        const auto next = m_entries.find(e.lruNext);
        if (next != m_entries.end()) next->second.lruPrev = e.lruPrev;
    } else if (m_lruTail == macroIdx) {
        m_lruTail = e.lruPrev;
    }

    e.lruPrev = e.lruNext = kNoChunk;
}

void BitstreamArena::lruPushBack(uint32_t macroIdx, Entry& e) {
    e.lruPrev = m_lruTail;
    e.lruNext = kNoChunk;
    if (m_lruTail != kNoChunk) {
        const auto tail = m_entries.find(m_lruTail);
        if (tail != m_entries.end()) tail->second.lruNext = macroIdx;
    } else {
        m_lruHead = macroIdx;
    }
    m_lruTail = macroIdx;
}

void BitstreamArena::lruTouch(uint32_t macroIdx, Entry& e) const {
    if (e.cls != BitstreamClass::Warm) return;   // durable entries are not members
    if (m_lruTail == macroIdx) return;           // already the hottest

    BitstreamArena* self = const_cast<BitstreamArena*>(this);
    self->lruUnlink(macroIdx, e);
    self->lruPushBack(macroIdx, e);
}

bool BitstreamArena::evictColdestWarm() {
    if (m_lruHead == kNoChunk) return false;

    const uint32_t victim = m_lruHead;
    ++m_counters.warmEvictions;
    dropEntry(victim);

    // AFTER the drop, so a callback that immediately re-reads the key from disk
    // finds the pool in the state the eviction left it rather than mid-way
    // through it. See setEvictionCallback(): the one listener is the sector
    // store's occupancy mirror, and a mirror updated before the entry actually
    // went would be wrong in the other direction for the length of this call.
    if (m_onEvict) m_onEvict(victim);
    return true;
}

void BitstreamArena::dropEntry(uint32_t macroIdx) {
    const auto it = m_entries.find(macroIdx);
    if (it == m_entries.end()) return;

    Entry& e = it->second;
    if (e.cls == BitstreamClass::Warm) lruUnlink(macroIdx, e);

    releaseBlock(e.sizeClass, e.block);

    m_counters.storedBytes -= e.bytes;
    m_counters.heldBytes   -= blockBytesFor(e.sizeClass);
    --m_counters.entries;
    switch (e.cls) {
        case BitstreamClass::Warm:      --m_counters.warmEntries;      break;
        case BitstreamClass::Durable:   --m_counters.durableEntries;   break;
        case BitstreamClass::Voxelized: --m_counters.voxelizedEntries; break;
    }

    m_entries.erase(it);
}

// ── IBitstreamStore ─────────────────────────────────────────────────────────

void BitstreamArena::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
    put(macroIdx, data, bytes, BitstreamClass::Durable);
}

void BitstreamArena::put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                         BitstreamClass cls) {
    if (!data || bytes == 0) return;

    const uint32_t sizeClass = sizeClassFor(bytes);
    if (sizeClass == UINT32_MAX) {
        // The top class is sized for the codec's worst case, so this is the
        // encoder reporting a container it says cannot exist. Refusing is the
        // safe half; the loud half is that a Durable refusal is lost user work,
        // and the caller cannot see the difference from here.
        ++m_counters.oversizeRejects;
        LOG_ERROR("[BitstreamArena] Refusing chunk {}: {} bytes is past the {}-byte largest "
                  "size class. A one-chunk container cannot legitimately be this large.",
                  macroIdx, bytes, kBitstreamMaxBlockBytes);
        return;
    }

    // A REPLACEMENT DROPS THE OLD ENTRY FIRST, and that is not merely tidiness:
    // reusing the block in place would be wrong whenever the new bytes land in a
    // different size class, which is most of the time -- density changes size
    // when it changes shape. Dropping first also means the budget sees the old
    // bytes leave before the new ones arrive, so a rewrite of the same chunk
    // cannot evict a stranger to make room for itself.
    const bool replacing = m_entries.find(macroIdx) != m_entries.end();
    if (replacing) {
        dropEntry(macroIdx);
        ++m_counters.replacements;
    }

    // Always succeeds: the last resort is a segment past the budget, which is a
    // counted overrun rather than a failure. See allocBlock's case 4 -- there is
    // no state in which this class both holds durable bytes and refuses to.
    const uint32_t block = allocBlock(sizeClass);

    Entry e;
    e.sizeClass = sizeClass;
    e.block     = block;
    e.bytes     = static_cast<uint32_t>(bytes);
    e.cls       = cls;

    std::memcpy(blockPtr(m_classes[sizeClass], block), data, bytes);

    const auto inserted = m_entries.emplace(macroIdx, e);
    if (cls == BitstreamClass::Warm) {
        // Newest is HOTTEST. A chunk that has just been banked is one the arena
        // has just stopped holding in L1, which makes it the most likely thing to
        // be asked for again, not the least.
        lruPushBack(macroIdx, inserted.first->second);
        ++m_counters.warmEntries;
    } else if (cls == BitstreamClass::Voxelized) {
        ++m_counters.voxelizedEntries;
    } else {
        ++m_counters.durableEntries;
    }

    ++m_counters.entries;
    m_counters.storedBytes += bytes;
    m_counters.heldBytes   += blockBytesFor(sizeClass);
    ++m_counters.puts;
}

const std::vector<uint8_t>* BitstreamArena::get(uint32_t macroIdx) const {
    const auto it = m_entries.find(macroIdx);
    if (it == m_entries.end()) {
        // NOT AN ERROR, and the pager depends on it not being one: for a warm
        // chunk this is "the cache does not have it, evaluate the CSG again",
        // which is the whole reason a bounded L2 is allowed to exist.
        ++m_counters.misses;
        return nullptr;
    }

    Entry& e = it->second;
    const SizeClass& sc = m_classes[e.sizeClass];

    m_view.assign(blockPtr(sc, e.block), blockPtr(sc, e.block) + e.bytes);

    lruTouch(macroIdx, e);
    ++m_counters.hits;
    return &m_view;
}

bool BitstreamArena::has(uint32_t macroIdx) const {
    // Deliberately does NOT touch the heat, and does not count a hit. has() is
    // asked by diagnostics and by tests; a probe is not a use, and letting the
    // metrics panel reorder the eviction queue would be a Heisenbug of the worst
    // kind -- one that only appears when the window is open.
    return m_entries.find(macroIdx) != m_entries.end();
}

size_t BitstreamArena::totalBytes() const {
    return m_counters.storedBytes;
}

// ── Beyond the interface ────────────────────────────────────────────────────

bool BitstreamArena::erase(uint32_t macroIdx) {
    if (m_entries.find(macroIdx) == m_entries.end()) return false;
    dropEntry(macroIdx);
    return true;
}

bool BitstreamArena::classOf(uint32_t macroIdx, BitstreamClass& outClass) const {
    const auto it = m_entries.find(macroIdx);
    if (it == m_entries.end()) return false;
    outClass = it->second.cls;
    return true;
}

size_t BitstreamArena::bytesOf(uint32_t macroIdx) const {
    const auto it = m_entries.find(macroIdx);
    return it == m_entries.end() ? 0 : it->second.bytes;
}

bool BitstreamArena::setClass(uint32_t macroIdx, BitstreamClass cls) {
    const auto it = m_entries.find(macroIdx);
    if (it == m_entries.end()) return false;

    Entry& e = it->second;
    if (e.cls == cls) return true;

    // The LRU list holds the warm entries and ONLY the warm entries -- see
    // validate(), which walks it and asserts exactly that. So a class change is
    // a membership change first and a counter adjustment second.
    if (e.cls == BitstreamClass::Warm) lruUnlink(macroIdx, e);

    switch (e.cls) {
        case BitstreamClass::Warm:      --m_counters.warmEntries;      break;
        case BitstreamClass::Durable:   --m_counters.durableEntries;   break;
        case BitstreamClass::Voxelized: --m_counters.voxelizedEntries; break;
    }

    e.cls = cls;

    switch (cls) {
        case BitstreamClass::Warm:      ++m_counters.warmEntries;      break;
        case BitstreamClass::Durable:   ++m_counters.durableEntries;   break;
        case BitstreamClass::Voxelized: ++m_counters.voxelizedEntries; break;
    }

    // At the HOT end. An entry that has just been written to disk is one the
    // session was using a moment ago, and linking it at the cold end would make
    // the very next allocation drop the layer the user is standing in.
    if (cls == BitstreamClass::Warm) lruPushBack(macroIdx, e);
    return true;
}

std::vector<uint32_t> BitstreamArena::heldChunks() const {
    std::vector<uint32_t> out;
    out.reserve(m_entries.size());

    // Warm ones in eviction order, so the caller can see WHICH one goes next
    // rather than merely how many there are.
    for (uint32_t i = m_lruHead; i != kNoChunk; ) {
        out.push_back(i);
        const auto it = m_entries.find(i);
        if (it == m_entries.end()) break;
        i = it->second.lruNext;
    }
    for (const auto& [macroIdx, e] : m_entries) {
        if (e.cls != BitstreamClass::Warm) out.push_back(macroIdx);
    }
    return out;
}

BitstreamArenaStats BitstreamArena::stats() const {
    return m_counters;
}

bool BitstreamArena::validate() const {
    bool ok = true;
    auto check = [&ok](const char* what, uint64_t got, uint64_t want) {
        if (got == want) return;
        LOG_ERROR("[BitstreamArena] drift: {} is {} but should be {}.", what, got, want);
        ok = false;
    };

    // ── The entries, counted the slow way ────────────────────────────────────
    uint32_t warm = 0, durable = 0, voxelized = 0;
    size_t stored = 0, held = 0;
    for (const auto& [macroIdx, e] : m_entries) {
        (void)macroIdx;
        switch (e.cls) {
            case BitstreamClass::Warm:      ++warm;      break;
            case BitstreamClass::Durable:   ++durable;   break;
            case BitstreamClass::Voxelized: ++voxelized; break;
        }
        stored += e.bytes;
        held   += blockBytesFor(e.sizeClass);

        if (e.bytes > blockBytesFor(e.sizeClass)) {
            LOG_ERROR("[BitstreamArena] entry of {} bytes is in a {}-byte block.",
                      e.bytes, blockBytesFor(e.sizeClass));
            ok = false;
        }
    }

    check("entries",        m_counters.entries,        m_entries.size());
    check("warmEntries",    m_counters.warmEntries,    warm);
    check("durableEntries", m_counters.durableEntries, durable);
    check("voxelizedEntries", m_counters.voxelizedEntries, voxelized);
    check("storedBytes",    m_counters.storedBytes,    stored);
    check("heldBytes",      m_counters.heldBytes,      held);

    // ── Every block accounted for exactly once ───────────────────────────────
    //
    // THE ONE THAT MATTERS. A block handed out twice means two chunks' bytes in
    // one place, which decodes as one chunk's density appearing in the other's
    // cell -- correct geometry, wrong cell, no error anywhere. A block that is in
    // neither an entry nor a free list is merely a leak.
    size_t pooled = 0;
    for (uint32_t c = 0; c < m_classes.size(); ++c) {
        const SizeClass& sc = m_classes[c];
        pooled += (size_t)sc.segments.size() * sc.blocksPerSegment * sc.blockBytes;

        std::vector<uint8_t> seen(sc.blocksTotal, 0);

        for (const uint32_t b : sc.freeBlocks) {
            if (b >= sc.blocksTotal) {
                LOG_ERROR("[BitstreamArena] class {} free list holds block {} of {}.",
                          c, b, sc.blocksTotal);
                ok = false;
                continue;
            }
            if (seen[b]++) {
                LOG_ERROR("[BitstreamArena] class {} block {} is in the free list twice.", c, b);
                ok = false;
            }
        }

        for (const auto& [macroIdx, e] : m_entries) {
            if (e.sizeClass != c) continue;
            if (e.block >= sc.blocksTotal) {
                LOG_ERROR("[BitstreamArena] chunk {} names block {} of {} in class {}.",
                          macroIdx, e.block, sc.blocksTotal, c);
                ok = false;
                continue;
            }
            if (seen[e.block]++) {
                LOG_ERROR("[BitstreamArena] class {} block {} is held twice (chunk {} is one "
                          "of them). Two chunks share one buffer.", c, e.block, macroIdx);
                ok = false;
            }
        }

        for (uint32_t b = 0; b < sc.blocksTotal; ++b) {
            if (seen[b] == 0) {
                LOG_ERROR("[BitstreamArena] class {} block {} is in neither an entry nor the "
                          "free list -- leaked.", c, b);
                ok = false;
            }
        }
    }
    check("pooledBytes", m_counters.pooledBytes, pooled);

    // ── The warm list: walkable, and exactly the warm entries ────────────────
    size_t walked = 0;
    uint32_t prev = kNoChunk;
    for (uint32_t i = m_lruHead; i != kNoChunk; ) {
        const auto it = m_entries.find(i);
        if (it == m_entries.end()) {
            LOG_ERROR("[BitstreamArena] the warm list holds chunk {}, which is not an entry.", i);
            return false;
        }
        if (it->second.cls != BitstreamClass::Warm) {
            LOG_ERROR("[BitstreamArena] durable chunk {} is in the warm eviction list -- it "
                      "would be dropped to make room.", i);
            ok = false;
        }
        if (it->second.lruPrev != prev) {
            LOG_ERROR("[BitstreamArena] warm list back link at chunk {} disagrees.", i);
            ok = false;
            break;
        }
        prev = i;
        i = it->second.lruNext;
        if (++walked > m_entries.size()) {
            LOG_ERROR("[BitstreamArena] the warm list has a cycle.");
            return false;
        }
    }
    if (prev != m_lruTail) {
        LOG_ERROR("[BitstreamArena] the warm tail is not the last chunk the head reaches.");
        ok = false;
    }
    check("warmListMembers", walked, warm);

    return ok;
}

} // namespace compute::svo
