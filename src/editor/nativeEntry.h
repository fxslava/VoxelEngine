#pragma once
#include <d3d12sdklayers.h>
#include <wrl/client.h>

namespace editor {
    int runNativeEditor(Microsoft::WRL::ComPtr<ID3D12InfoQueue>* debugQueue);
}
