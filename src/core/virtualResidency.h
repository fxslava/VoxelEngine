#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// The sinks own their coordinate systems, feedback, memory and fences. Only
// world boxes cross the boundary. All other policy operates on local keys.
namespace core::virtualPages {
using Bounds = std::array<float,6>;
using Vista = std::vector<Bounds>;

inline bool cut(float dx, float dy, float dz, float reach) {
    return std::abs(dx)>reach || std::abs(dy)>reach || std::abs(dz)>reach;
}
inline uint64_t retainSince(uint64_t tick, bool slack) {
    return slack ? tick - std::min<uint64_t>(24,tick) : UINT64_MAX;
}
inline bool cold(uint64_t last, uint64_t retainSince) {
    return !last || last < retainSince;
}

// Coarse dependencies precede refinements. Guarantees and distance break
// ties within each level, then the sink's key makes GPU arrival order moot.
template<class Key>
bool before(int levelA, bool guaranteedA, float distanceA, const Key& keyA,
            int levelB, bool guaranteedB, float distanceB, const Key& keyB) {
    if (levelA != levelB) return levelA > levelB;
    if (guaranteedA != guaranteedB) return guaranteedA;
    if (distanceA != distanceB) return distanceA < distanceB;
    return keyA < keyB;
}

template<class T>
void merge(T& entry, float distance, bool guaranteed) {
    entry.distSq = std::min(entry.distSq, distance);
    entry.guaranteed |= guaranteed;
}

template<class Key, class More, class Parent, class Visit>
void ancestors(Key key, More more, Parent parent, Visit visit) {
    while (more(key)) {
        key = parent(key);
        if (!visit(key)) break;
    }
}

inline unsigned grants(size_t demand, unsigned budget, size_t free, size_t victims) {
    return unsigned(std::min<size_t>({demand, budget, free+victims}));
}

template<class Key>
bool evictFirst(unsigned retentionA, uint64_t lastA, const Key& a,
                unsigned retentionB, uint64_t lastB, const Key& b) {
    if (retentionA != retentionB) return retentionA > retentionB;
    if (lastA != lastB) return lastA < lastB;
    return a < b;
}

// A changed dependency dirties an existing entry without withdrawing
// ownership. Sinks decide if a stale payload can participate in a handoff.
template<class Table, class Changed, class Mark>
void refresh(Table& pages, Changed changed, Mark mark) {
    for (auto& [key, entry] : pages)
        if (changed(key)) mark(key,entry);
}
} // namespace core::virtualPages
