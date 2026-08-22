#include "editor/voxelLayerReconcile.h"

#include <algorithm>
#include <unordered_set>

namespace editor {
    std::vector<uint64_t> planVoxelLayerReconcile(const std::vector<uint64_t>& registered,
                                                  const std::vector<uint64_t>& claimed,
                                                  uint64_t inFlight) {
        std::vector<uint64_t> orphaned;
        if (registered.empty()) return orphaned;

        std::unordered_set<uint64_t> claims;
        claims.reserve(claimed.size() * 2);
        for (const uint64_t uuid : claimed) claims.insert(uuid);

        for (const uint64_t uuid : registered) {
            if (uuid == inFlight && inFlight != 0) continue;
            if (claims.count(uuid) != 0) continue;
            orphaned.push_back(uuid);
        }

        return orphaned;
    }

}
