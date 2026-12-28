#pragma once
#include "core/vgTrace.h"

#include "core/graphicsOptions.h"
#include <d3d12.h>
#include <algorithm>

namespace dxcompute {
    // The shader specialization and the CPU indexing must agree for the
    // lifetime of the process, including the shared density program cache.
    inline bool flatGroups() {
        static const bool enabled = core::graphicsOption("ISOLITH_FLAT_GROUPS", 0, 0, 1) != 0;
        return enabled;
    }

    // Keep resources and descriptors bound for the complete generation.
    // Each chunk addresses disjoint output via an absolute job index. The
    // caller sets the base to zero with the rest of the root constants.
    inline void dispatchPages(ID3D12GraphicsCommandList* list, unsigned root, unsigned offset,
                              unsigned pages, unsigned groupsPerPage, unsigned width) {
        const bool flat = groupsPerPage == 1 || flatGroups();
        const unsigned limit = flat ? D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION / groupsPerPage
                                    : D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
        const unsigned step = width ? (std::min)(width, limit) : limit;
        for (unsigned first = 0; first < pages; first += step) {
            const unsigned n = (std::min)(step, pages - first);
            if (first) list->SetComputeRoot32BitConstant(root, first, offset);
            if (flat) vgtrace::dispatch(list,groupsPerPage * n, 1, 1);
            else vgtrace::dispatch(list,groupsPerPage, n, 1);
        }
        // The next pass may be a whole-set scan or a dependent smooth dab.
        if (pages > step) list->SetComputeRoot32BitConstant(root, 0, offset);
    }
}
