#pragma once

#include "physics/voxelCollisionBridge.h"

#include <array>
#include <optional>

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

    // Single owner. Workers receive ticket copies and immutable input snapshots.
    // Drain source changes before publishing under the source publication guard.
    // Only the owner touches the installed world, between fixed steps and queries.
    class TerrainPublication {
    public:
        static constexpr size_t maxPages = 512;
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
            if (index != count) pages[index] = pages[--count];
        }

        void replaceScene() {
            ++epoch;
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

        size_t find(const ChunkKey& key) const {
            for (size_t i = 0; i < count; ++i)
                if (pages[i].key == key) return i;
            return count;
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
