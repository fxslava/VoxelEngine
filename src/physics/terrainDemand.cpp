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
            Double3 low, high, start, halfExtent;
            Double3 travel;
        };

        double gap(double a, double b, double c, double d) {
            return std::max({a - d, c - b, 0.0});
        }

        // Segment vs a box dilated by the body and detail margin. A swept
        // AABB alone would spend most of the queue on the corners of a
        // diagonal braking path. Returns entry fraction or infinity.
        double corridor(const Sweep& s, Double3 a, Double3 b, double margin) {
            double enter=0, leave=1;
            const auto slab=[&](double p,double v,double h,double lo,double hi) {
                lo-=h+margin;
                hi+=h+margin;
                if (v==0) return p>=lo && p<=hi;
                double from=(lo-p)/v, to=(hi-p)/v;
                if (from>to) std::swap(from,to);
                enter=std::max(enter,from);
                leave=std::min(leave,to);
                return enter<=leave;
            };
            const auto p=s.start,v=s.travel,h=s.halfExtent;
            if (slab(p.x,v.x,h.x,a.x,b.x) && slab(p.y,v.y,h.y,a.y,b.y) &&
                slab(p.z,v.z,h.z,a.z,b.z)) return enter;
            return INFINITY;
        }

        struct Candidate {
            ChunkKey key;
            double distance, startDistance;
            bool outsideCentre;

            bool operator<(const Candidate& other) const {
                // First cover each body's centre, then all present contacts,
                // before allocating pages solely for predicted movement.
                auto rank = [](const Candidate& n) {
                    return std::tie(n.distance, n.outsideCentre, n.startDistance,
                                    n.key.lod, n.key.x, n.key.y, n.key.z);
                };
                return rank(*this) > rank(other);
            }
        };
    }

    uint32_t terrainDemandLod(double distance, const DemandPolicy& policy) {
        if (policy.nested) {
            for (uint32_t lod = 0; lod < 4; ++lod)
                if (distance <= policy.radii[lod]) return lod;
        }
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
            policy.maxPages > 1024 || bodies.size() > 32) return result;
        const bool driving=policy.prediction!=0;
        if (driving && (!std::isfinite(policy.prediction) || policy.prediction<policy.reach ||
                        !std::isfinite(policy.detail) || policy.detail<0 || policy.detail>policy.reach))
            return result;
        if (policy.nested) {
            if (policy.refine.size() > 512) return result;
            double previous = 0;
            for (double radius : policy.radii) {
                if (!std::isfinite(radius) || radius < previous || radius > 200) return result;
                previous = radius;
            }
        }

        std::vector<Sweep> sweeps;
        for (const auto& b : bodies) {
            const auto c = b.centre, h = b.halfExtent, v = b.velocity;
            double horizon=seconds;
            if (driving) {
                const double speed=std::hypot(v.x,v.y,v.z);
                if (!std::isfinite(speed)) return result;
                // At a nominal 7.5 m/s², v² / (2a) plus the measured latency.
                // This only predicts demand, never modifies physical velocity.
                if (speed>0) horizon=std::min(policy.prediction/speed,seconds+speed/15.);
            }
            const Double3 travel{v.x*horizon,v.y*horizon,v.z*horizon};
            const Double3 end{c.x + travel.x, c.y + travel.y, c.z + travel.z};
            if (!finite3(c) || !finite3(h) || !finite3(end) || h.x < 0 || h.y < 0 || h.z < 0) return result;
            Sweep sweep{{std::min(c.x, end.x) - h.x, std::min(c.y, end.y) - h.y, std::min(c.z, end.z) - h.z},
                        {std::max(c.x, end.x) + h.x, std::max(c.y, end.y) + h.y, std::max(c.z, end.z) + h.z}, c, h, travel};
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
            Candidate candidate{key, INFINITY, INFINITY, true};
            for (const auto& s : sweeps) {
                const auto a = s.low, b = s.high, p = s.start;
                double distance = std::hypot(gap(a.x,b.x,lo.x,hi.x), gap(a.y,b.y,lo.y,hi.y),
                                                   gap(a.z,b.z,lo.z,hi.z));
                if (!driving && (distance > policy.reach || distance > candidate.distance)) continue;
                const auto h = s.halfExtent;
                const double start = std::hypot(gap(p.x-h.x,p.x+h.x,lo.x,hi.x),
                                                gap(p.y-h.y,p.y+h.y,lo.y,hi.y),
                                                gap(p.z-h.z,p.z+h.z,lo.z,hi.z));
                if (driving) {
                    if (start>policy.prediction) continue;
                    distance=start<=policy.reach ? start : INFINITY;
                    if (std::isfinite(corridor(s,lo,hi,policy.detail))) {
                        // Only actual contacts score zero. Prioritize near-term
                        // travel before filling lateral and trailing regions.
                        distance=std::min(distance,start*.25);
                    }
                    if (!std::isfinite(distance) || distance>candidate.distance) continue;
                }
                // A centre on a shared face owns one page for ordering only.
                // All touching neighbours still participate in the closed sweep.
                auto inside = [](double x, double low, double high, double limit) {
                    return x >= low && (x < high || (x == high && high == limit));
                };
                const bool owns = inside(p.x,lo.x,hi.x,grid.high.x) &&
                    inside(p.y,lo.y,hi.y,grid.high.y) && inside(p.z,lo.z,hi.z,grid.high.z);
                candidate.startDistance = distance < candidate.distance ? start :
                    std::min(start, candidate.startDistance);
                candidate.distance = distance;
                if (owns) candidate.outsideCentre = false;
            }
            if (candidate.distance <= (driving ? policy.prediction : policy.reach)) queue.push(candidate);
        };
        enqueue({0,0,0,root});
        // Budget traversal as well as output, including split nodes and rejects.
        const size_t nodeLimit = 1 + 8 * (32 + policy.maxPages);
        while (!queue.empty()) {
            const auto next = queue.top();
            queue.pop();
            const auto k = next.key;
            const bool split = k.lod > (driving ? 0u : terrainDemandLod(next.distance, policy)) ||
                (policy.nested && k.lod > 0 &&
                 std::find(policy.refine.begin(), policy.refine.end(), k) != policy.refine.end());
            if (result.pages.size() == policy.maxPages ||
                (split && result.nodesTested + 8 > nodeLimit)) {
                result.status = TerrainDemand::Status::Exhausted;
                break;
            }
            if (!split) {
                result.pages.push_back({k, next.distance});
                continue;
            }
            for (int i = 0; i < 8; ++i)
                enqueue({2*k.x + (i&1), 2*k.y + ((i>>1)&1), 2*k.z + (i>>2), k.lod-1});
        }
        return result;
    }
}
