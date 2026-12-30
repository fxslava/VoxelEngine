#pragma once
#include "geometry/mesh.h"
#include <map>
#include <memory>

namespace geometry {
    using Asset = std::shared_ptr<const Mesh>;
    // Scene lifetime, including imports awaiting placement and undo records.
    struct Library {
        std::map<std::string, Asset> assets;

        Asset find(const std::string& id) const {
            auto it = assets.find(id);
            return it == assets.end() ? nullptr : it->second;
        }
        Asset add(Mesh mesh) {
            auto id = mesh.id;
            return assets.try_emplace(id, std::make_shared<const Mesh>(std::move(mesh))).first->second;
        }
        Asset resolve(const std::string& uri) const {
            return uri.compare(0, 11, "geometry://") == 0 ? find(uri.substr(11)) : nullptr;
        }
    };
}
