#include "physics/terrainDemand.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <tuple>

namespace physics {
    namespace {
        bool finite3(Double3 v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        bool validGrid(const DemandGrid& g) {
            return finite3(g.low) && finite3(g.high) && g.low.x < g.high.x &&
                g.low.y < g.high.y && g.low.z < g.high.z &&
                g.pitch > 0 && std::isfinite(std::ldexp(g.pitch, 36));
        }

        // Higher levels are virtual traversal nodes only. A single such root
        // avoids a linear scan of every L10 page in an enormous world.
        bool bounds(const DemandGrid& g, ChunkKey key, Double3& lo, Double3& hi) {
            const double span = std::ldexp(g.pitch * 32, int(key.lod));
            lo = {g.low.x + span * key.x, g.low.y + span * key.y, g.low.z + span * key.z};
            hi = {std::min(g.high.x, g.low.x + span * (key.x + 1.0)),
                  std::min(g.high.y, g.low.y + span * (key.y + 1.0)),
                  std::min(g.high.z, g.low.z + span * (key.z + 1.0))};
            return lo.x < hi.x && lo.y < hi.y && lo.z < hi.z;
        }

        struct Sweep {
            Double3 low, high, start;
        };

        double gap(double a, double b, double c, double d) {
            return std::max({a - d, c - b, 0.0});
        }

        struct Candidate {
            ChunkKey key;
            double distance, startDistance;

            bool operator<(const Candidate& other) const {
                // Invert the queue. Prefer current contacts over predicted ones,
                // descending equal-distance branches before expanding more peers.
                auto rank = [](const Candidate& n) {
                    return std::tie(n.distance, n.startDistance, n.key.lod, n.key.x, n.key.y, n.key.z);
                };
                return rank(*this) > rank(other);
            }
        };
    }

    uint32_t terrainDemandLod(double distance) {
        // Thresholds avoid rounding a point exactly on a ring up one level.
        for (uint32_t lod = 4; lod < 10; ++lod) {
            if (distance <= 200.0 * std::sqrt(double(1u << (lod - 4)))) return lod;
        }
        return 10;
    }

    bool terrainPageBounds(const DemandGrid& grid, ChunkKey key, Double3& low, Double3& high) {
        return validGrid(grid) && key.lod <= 10 && key.x >= 0 && key.y >= 0 && key.z >= 0 &&
            bounds(grid, key, low, high);
    }

    TerrainDemand planTerrainDemand(const DemandGrid& grid, const std::vector<DemandBody>& bodies,
                                    const DemandPolicy& policy) {
        TerrainDemand result;
        const double seconds = policy.readySeconds + policy.marginSeconds;
        if (!validGrid(grid) || !std::isfinite(seconds) || policy.readySeconds < 0 ||
            policy.marginSeconds < 0 || !std::isfinite(policy.reach) || policy.reach < 0 ||
            policy.contactLod < 2 || policy.contactLod > 4 || !std::isfinite(policy.contactRadius) ||
            policy.contactRadius < 0 || policy.maxPages > 512 || bodies.size() > 32) return result;

        std::vector<Sweep> sweeps;
        for (const auto& b : bodies) {
            const auto c = b.centre, h = b.halfExtent, v = b.velocity;
            const Double3 end{c.x + v.x * seconds, c.y + v.y * seconds, c.z + v.z * seconds};
            if (!finite3(c) || !finite3(h) || !finite3(end) || h.x < 0 || h.y < 0 || h.z < 0) return result;
            Sweep sweep{{std::min(c.x, end.x) - h.x, std::min(c.y, end.y) - h.y, std::min(c.z, end.z) - h.z},
                        {std::max(c.x, end.x) + h.x, std::max(c.y, end.y) + h.y, std::max(c.z, end.z) + h.z}, c};
            if (!finite3(sweep.low) || !finite3(sweep.high)) return result;
            sweeps.push_back(sweep);
        }

        const double extent = std::max({grid.high.x - grid.low.x, grid.high.y - grid.low.y,
                                        grid.high.z - grid.low.z});
        unsigned root = 10;
        while (root <= 31 && std::ldexp(32 * grid.pitch, int(root)) < extent) ++root;
        if (root > 31) return result;

        result.status = TerrainDemand::Status::Complete;
        if (sweeps.empty()) return result;
        std::priority_queue<Candidate> queue;
        auto enqueue = [&](ChunkKey key) {
            ++result.nodesTested;
            Double3 lo, hi;
            if (!bounds(grid, key, lo, hi)) return;
            Candidate candidate{key, INFINITY, INFINITY};
            for (const auto& s : sweeps) {
                const auto a = s.low, b = s.high, p = s.start;
                const double distance = std::hypot(gap(a.x,b.x,lo.x,hi.x), gap(a.y,b.y,lo.y,hi.y),
                                                   gap(a.z,b.z,lo.z,hi.z));
                if (distance > policy.reach || distance > candidate.distance) continue;
                const double start = std::hypot(gap(p.x,p.x,lo.x,hi.x), gap(p.y,p.y,lo.y,hi.y),
                                                gap(p.z,p.z,lo.z,hi.z));
                if (distance < candidate.distance || start < candidate.startDistance)
                    candidate = {key, distance, start};
            }
            if (candidate.distance <= policy.reach) queue.push(candidate);
        };
        enqueue({0,0,0,root});
        // Budget traversal as well as output, including split nodes and rejects.
        const size_t nodeLimit = 1 + 8 * (32 + policy.maxPages);
        while (!queue.empty()) {
            const auto next = queue.top();
            queue.pop();
            const auto k = next.key;
            uint32_t target = terrainDemandLod(next.distance);
            if (policy.contactLod < 4 && next.distance <= policy.contactRadius)
                target = policy.contactLod;
            if (result.pages.size() == policy.maxPages ||
                (k.lod > target && result.nodesTested + 8 > nodeLimit)) {
                result.status = TerrainDemand::Status::Exhausted;
                break;
            }
            if (k.lod <= target) {
                result.pages.push_back({k, next.distance});
                continue;
            }
            for (int i = 0; i < 8; ++i)
                enqueue({2*k.x + (i&1), 2*k.y + ((i>>1)&1), 2*k.z + (i>>2), k.lod-1});
        }
        return result;
    }
}
