#include "compute/svo/bitstreamArena.h"

#include "compute/cuda/voxelCodec.h"
#include "compute/svo/sectorSpace.h"
#include "core/logger.h"

#include <algorithm>
#include <cstring>

namespace compute::svo {
static_assert(kBitstreamMaxBlockBytes >=
                  kVoxelBitstreamHeaderSize + kVoxelTOCEntrySize + 2u * 32768u,
              "The largest size class must hold the codec's worst case for one chunk.");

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

const char* toString(VoxelStorageMode mode) {
    switch (mode) {
        case VoxelStorageMode::Compressed: return "compressed";
        case VoxelStorageMode::Raw:        return "raw";
        case VoxelStorageMode::Inherit:    return "inherit";
    }
    return "?";
}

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

void BitstreamArena::initialize(const BitstreamArenaConfig& config) {
    m_config = config;

    if (m_config.segmentBytes < kBitstreamMinBlockBytes) {
        m_config.segmentBytes = kBitstreamMinBlockBytes;
    }
    if (m_config.budgetBytes < m_config.segmentBytes) {
        LOG_WARN("[BitstreamArena] budget {} B is below one segment ({} B); raising it. "
                 "Anything smaller cannot hold the codec's worst case without reporting "
                 "an overrun for it.", m_config.budgetBytes, m_config.segmentBytes);
        m_config.budgetBytes = m_config.segmentBytes;
    }

    m_classes.clear();
    m_classes.resize(kBitstreamSizeClasses);
    for (uint32_t c = 0; c < kBitstreamSizeClasses; ++c) {
        SizeClass& sc = m_classes[c];
        sc.blockBytes = blockBytesFor(c);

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

    m_view.clear();
    m_view.shrink_to_fit();
}

void BitstreamArena::clear() {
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

    for (uint32_t b = sc.blocksTotal; b-- > first; ) sc.freeBlocks.push_back(b);

    m_counters.pooledBytes += segBytes;
}

uint32_t BitstreamArena::allocBlock(uint32_t sizeClass) {
    SizeClass& sc = m_classes[sizeClass];

    if (!sc.freeBlocks.empty()) {
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    const size_t segBytes = (size_t)sc.blocksPerSegment * sc.blockBytes;

    if (m_counters.pooledBytes + segBytes <= m_config.budgetBytes) {
        growClass(sizeClass);
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    while (sc.freeBlocks.empty() && evictColdestWarm()) {
    }
    if (!sc.freeBlocks.empty()) {
        const uint32_t block = sc.freeBlocks.back();
        sc.freeBlocks.pop_back();
        return block;
    }

    ++m_counters.budgetOverruns;
    growClass(sizeClass);

    const uint32_t block = sc.freeBlocks.back();
    sc.freeBlocks.pop_back();
    return block;
}

void BitstreamArena::releaseBlock(uint32_t sizeClass, uint32_t block) {
    m_classes[sizeClass].freeBlocks.push_back(block);
}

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
    if (e.cls != BitstreamClass::Warm) return;
    if (m_lruTail == macroIdx) return;

    BitstreamArena* self = const_cast<BitstreamArena*>(this);
    self->lruUnlink(macroIdx, e);
    self->lruPushBack(macroIdx, e);
}

bool BitstreamArena::evictColdestWarm() {
    if (m_lruHead == kNoChunk) return false;

    const uint32_t victim = m_lruHead;
    ++m_counters.warmEvictions;
    dropEntry(victim);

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

void BitstreamArena::put(uint32_t macroIdx, const uint8_t* data, size_t bytes) {
    put(macroIdx, data, bytes, BitstreamClass::Durable);
}

void BitstreamArena::put(uint32_t macroIdx, const uint8_t* data, size_t bytes,
                         BitstreamClass cls) {
    if (!data || bytes == 0) return;

    const uint32_t sizeClass = sizeClassFor(bytes);
    if (sizeClass == UINT32_MAX) {
        ++m_counters.oversizeRejects;
        LOG_ERROR("[BitstreamArena] Refusing chunk {}: {} bytes is past the {}-byte largest "
                  "size class. A one-chunk container cannot legitimately be this large.",
                  macroIdx, bytes, kBitstreamMaxBlockBytes);
        return;
    }

    const bool replacing = m_entries.find(macroIdx) != m_entries.end();
    if (replacing) {
        dropEntry(macroIdx);
        ++m_counters.replacements;
    }

    const uint32_t block = allocBlock(sizeClass);

    Entry e;
    e.sizeClass = sizeClass;
    e.block     = block;
    e.bytes     = static_cast<uint32_t>(bytes);
    e.cls       = cls;

    std::memcpy(blockPtr(m_classes[sizeClass], block), data, bytes);

    const auto inserted = m_entries.emplace(macroIdx, e);
    if (cls == BitstreamClass::Warm) {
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

bool BitstreamArena::copyDurable(uint32_t key, std::vector<uint8_t>& out) const {
    const auto it = m_entries.find(key);
    if (it == m_entries.end() || it->second.cls == BitstreamClass::Warm) return false;
    const auto& entry = it->second;
    const auto* start = blockPtr(m_classes[entry.sizeClass], entry.block);
    out.assign(start, start + entry.bytes);
    return true;
}

bool BitstreamArena::has(uint32_t macroIdx) const {
    return m_entries.find(macroIdx) != m_entries.end();
}

size_t BitstreamArena::totalBytes() const {
    return m_counters.storedBytes;
}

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

    if (cls == BitstreamClass::Warm) lruPushBack(macroIdx, e);
    return true;
}

std::vector<uint32_t> BitstreamArena::heldChunks() const {
    std::vector<uint32_t> out;
    out.reserve(m_entries.size());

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

}
