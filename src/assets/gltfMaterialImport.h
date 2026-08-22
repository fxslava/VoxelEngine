#pragma once
#include "scene/sceneComponents.h"

#include <string>

namespace core {
    bool importGltfMaterial(const std::string& uri, MaterialAsset& outMaterial);

    bool isGltfUri(const std::string& uri);
}
