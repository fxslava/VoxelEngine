#pragma once

#include "physics/voxelCollisionBridge.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <unordered_map>

namespace physics {
    enum class TerrainOccupancy { Missing, Empty, Solid, Mesh };
    enum class TerrainChange { MayAddSolid, RemovalOnly };
    enum class TerrainPublishResult { Installed, Obsolete, Deferred, Failed };

    // The source token covers the entire sampling footprint, including previews.
    // It may be zero or return to an earlier value when a stroke is withdrawn.
    struct TerrainTicket {
        uint64_t epoch;
        ChunkKey key;
        uint64_t revision;
        uint64_t generation;
    };

    struct TerrainPageState {
        TerrainOccupancy installed = TerrainOccupancy::Missing;
        uint64_t installedRevision = 0;
        uint64_t desiredRevision = 0;
        bool stale = false;
        bool guarded = true; // Missing or potentially newly occupied. Clamp entry.
        bool inFlight = false;
    };

    // Region where a retained collider may differ from the latest expression.
    // Accumulate all superseding edits until a replacement is installed.
    // Unbounded source changes must never be relaxed by a later local edit.
    class TerrainSweepGuard {
    public:
        void invalidateAll() { unbounded=true; }
        void include(Double3 a,Double3 b,double margin) {
            if(unbounded) return;
            if(!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
               !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z) ||
               !std::isfinite(margin) || !(margin>0) || a.x>b.x || a.y>b.y || a.z>b.z) {
                invalidateAll();
                return;
            }
            a={a.x-margin,a.y-margin,a.z-margin};
            b={b.x+margin,b.y+margin,b.z+margin};
            if(!bounded) { low=a; high=b; bounded=true; return; }
            low={(std::min)(low.x,a.x),(std::min)(low.y,a.y),(std::min)(low.z,a.z)};
            high={(std::max)(high.x,b.x),(std::max)(high.y,b.y),(std::max)(high.z,b.z)};
        }
        bool unchanged(Double3 a,Double3 b) const {
            return bounded && !unbounded &&
                (a.x>high.x || a.y>high.y || a.z>high.z || b.x<low.x || b.y<low.y || b.z<low.z);
        }
    private:
        bool bounded=false,unbounded=false;
        Double3 low{},high{};
    };

    // Single owner. Workers receive ticket copies and immutable input snapshots.
    // Drain source changes before publishing under the source publication guard.
    // Only the owner touches the installed world, between fixed steps and queries.
    class TerrainPublication {
    public:
        static constexpr size_t maxPages = 1024;
        static constexpr size_t maxOutstanding = 8;
        static constexpr size_t maxPerStep = 4;

        TerrainPublication() = default;
        TerrainPublication(const TerrainPublication&) = delete;
        TerrainPublication& operator=(const TerrainPublication&) = delete;

        size_t size() const { return count; }
        size_t outstanding() const { return busy; }
        uint64_t rejected() const { return obsolete; }
        void beginStep() { attempts = 0; }

        TerrainPageState state(const ChunkKey& key) const {
            const auto index = find(key);
            return index == count ? TerrainPageState{} : pages[index].state;
        }

        // Repeated observations of one token coalesce. A removal may retain an
        // old obstruction, but must never clear a guard set by an earlier add.
        bool demand(const ChunkKey& key, uint64_t revision,
                    TerrainChange change = TerrainChange::MayAddSolid) {
            const auto index = find(key);
            if (index == count) {
                if (count == maxPages) return false;
                lookup.emplace(key,count);
                pages[count++] = Page{key};
            }
            auto& page = pages[index];
            auto& s = page.state;
            if (s.desiredRevision != revision) {
                s.desiredRevision = revision;
                s.stale = s.installed != TerrainOccupancy::Missing;
                s.guarded |= change == TerrainChange::MayAddSolid;
                page.superseded = s.inFlight;
            }
            return true;
        }

        // One physical job per live page. While it drains, edits only update
        // demand. A subsequent request captures the latest revision directly.
        std::optional<TerrainTicket> request(const ChunkKey& key) {
            const auto index = find(key);
            if (index == count || busy == maxOutstanding) return {};
            auto& page = pages[index];
            auto& s = page.state;
            if (s.inFlight || (!s.stale && s.installed != TerrainOccupancy::Missing)) return {};
            for (auto& job : jobs) {
                if (job.generation) continue;
                job = {epoch, key, s.desiredRevision, ++sequence};
                page.generation = job.generation;
                page.superseded = false;
                s.inFlight = true;
                ++busy;
                return job;
            }
            return {};
        }

        // Withdraw only after retiring the corresponding installed collider.
        // Old jobs still own resources until the worker reports completion.
        void withdraw(const ChunkKey& key) {
            const auto index = find(key);
            if (index == count) return;
            lookup.erase(key);
            if (index != --count) {
                pages[index] = pages[count];
                lookup.at(pages[index].key) = index;
            }
        }

        void replaceScene() {
            ++epoch;
            lookup.clear();
            count = 0;
        }

        // Called only by the step owner. An obsolete queued request can be
        // reclaimed without waiting for a worker or dispatching obsolete work.
        bool current(const TerrainTicket& ticket) {
            auto* page = owner(ticket);
            return page && !page->superseded && page->state.inFlight &&
                   page->state.desiredRevision == ticket.revision && match(ticket);
        }

        // A cancelled or failed producer must return its ticket exactly once.
        bool discard(const TerrainTicket& ticket) {
            auto* job = match(ticket);
            if (!job) return false;
            release(*job, owner(ticket));
            return true;
        }

        // Install replaces the previous shape or removes it for proven uniform
        // pages. On failure it must leave the previous shape intact. A deferred
        // result retains its ticket and payload for revalidation next step.
        template<class Install>
        TerrainPublishResult publish(const TerrainTicket& ticket, TerrainOccupancy occupancy,
                                     Install&& install) {
            using Result = TerrainPublishResult;
            auto* job = match(ticket);
            auto* page = owner(ticket);
            if (!job || !page || page->superseded || page->state.desiredRevision != ticket.revision) {
                if (job) release(*job, page);
                ++obsolete;
                return Result::Obsolete;
            }
            if (occupancy == TerrainOccupancy::Missing) {
                release(*job, page);
                return Result::Failed;
            }
            if (attempts == maxPerStep) return Result::Deferred;
            ++attempts;
            const bool ok = install(ticket, occupancy);
            release(*job, page);
            if (!ok) return Result::Failed;
            auto& s = page->state;
            s.installed = occupancy;
            s.installedRevision = ticket.revision;
            s.stale = s.guarded = false;
            return Result::Installed;
        }

    private:
        struct Page {
            ChunkKey key;
            TerrainPageState state{};
            uint64_t generation = 0;
            bool superseded = false;
        };

        // The owner checks each wanted page every display frame. An index
        // keeps that sweep linear as the preparation radius grows.
        struct KeyHash {
            size_t operator()(const ChunkKey& k) const {
                return uint32_t(k.x)*73856093u ^ uint32_t(k.y)*19349663u ^
                       uint32_t(k.z)*83492791u ^ k.lod*2654435761u;
            }
        };
        std::unordered_map<ChunkKey,size_t,KeyHash> lookup;

        size_t find(const ChunkKey& key) const {
            const auto it=lookup.find(key);
            return it==lookup.end() ? count : it->second;
        }

        Page* owner(const TerrainTicket& ticket) {
            if (ticket.epoch != epoch) return nullptr;
            const auto index = find(ticket.key);
            return index != count && pages[index].generation == ticket.generation
                ? &pages[index] : nullptr;
        }

        TerrainTicket* match(const TerrainTicket& ticket) {
            for (auto& job : jobs)
                if (job.generation && job.generation == ticket.generation &&
                    job.epoch == ticket.epoch && job.key == ticket.key &&
                    job.revision == ticket.revision) return &job;
            return nullptr;
        }

        void release(TerrainTicket& job, Page* page) {
            job.generation = 0;
            --busy;
            if (page) page->state.inFlight = false;
        }

        std::array<Page, maxPages> pages{};
        std::array<TerrainTicket, maxOutstanding> jobs{};
        size_t count = 0, busy = 0, attempts = 0;
        uint64_t epoch = 1, sequence = 0, obsolete = 0;
    };
}
