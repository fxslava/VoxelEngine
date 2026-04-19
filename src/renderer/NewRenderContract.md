# 📖 Руководство: Как добавить новый Constant Buffer (CBV)

Добавление нового константного буфера требует синхронизации данных между HLSL-шейдерами и C++ кодом, а также обновления глобальной Root Signature.

В качестве примера добавим гипотетический буфер `b5` для данных погоды (`WeatherData`).

### Шаг 1: Обновление HLSL контракта (`common.hlsli`)
Сначала резервируем новый регистр на стороне GPU.
1. Открой `common.hlsli`.
2. Найди следующий свободный слот `register(bX)`.
3. Объяви `cbuffer` с нужными полями.

```hlsl
// ==========================================
// [NEW] b5 - Данные о погоде и ветре
// ==========================================
cbuffer WeatherData : register(b5)
{
    float3 windDirection;
    float  windSpeed;
    float  rainIntensity;
    float3 _pad; // Выравнивание до 16 байт
};
```
*Правило: Всегда помни про выравнивание HLSL (упаковка по 16 байт / `float4`).*

### Шаг 2: Создание C++ структуры (`renderContracts.h`)
Теперь нужно создать зеркальное отражение этой структуры на стороне CPU.
1. Открой `renderContracts.h`.
2. Добавь структуру. 
3. **Критически важно:** Добавь `alignas(256)`. Это аппаратное требование DirectX 12 для Constant Buffer Views!

```cpp
// ==========================================
// [NEW] Register: b5 (Weather Data)
// ==========================================
struct alignas(256) WeatherData {
    DirectX::XMFLOAT3 windDirection;
    float             windSpeed;
    float             rainIntensity;
    DirectX::XMFLOAT3 _pad; // Заполняем пустоту, чтобы совпасть с HLSL
};
```

### Шаг 3: Регистрация слота в Root Signature Enum (`d3d12CommandList.h`)
Движок должен знать, под каким индексом (Root Parameter Index) этот буфер будет лежать в Root Signature.
1. Открой `d3d12CommandList.h`.
2. Найди `enum class GlobalRootSignatureSlot`.
3. Добавь новый слот **И ОБЯЗАТЕЛЬНО СДВИНЬ** индексы Bindless-таблиц вниз!

```cpp
enum class GlobalRootSignatureSlot : UINT {
    PushConstants     = 0, // b0
    SceneDataCBV      = 1, // b1
    MaterialDataCBV   = 2, // b2
    LightingDataCBV   = 3, // b3
    VoxelWorldDataCBV = 4, // b4
    WeatherDataCBV    = 5, // b5 [NEW] <-- НАШ НОВЫЙ БУФЕР
    BindlessSRV       = 6, // t0 (Сдвинуто с 5 на 6!)
    BindlessUAV       = 7  // u0 (Сдвинуто с 6 на 7!)
};
```
*Внимание: Если забудешь сдвинуть `BindlessSRV` и `BindlessUAV`, дескрипторные таблицы затрут твой новый буфер!*

### Шаг 4: Сборка Root Signature (`pipelineManager.cpp`)
Физическое добавление слота в объект Root Signature при инициализации рендера.
1. Открой `pipelineManager.cpp`.
2. В методе `buildGlobalRootSignature` добавь вызов `.addConstantBufferView(...)` для нового слота.

```cpp
void PipelineManager::buildGlobalRootSignature() {
    globalRootSignature = rootSignatureBuilder()
        .setFlags(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT)
        
        .addConstants(4, 0, 0, D3D12_SHADER_VISIBILITY_ALL)       // Слот 0: b0 (PushConstants)
        .addConstantBufferView(1, 0, D3D12_SHADER_VISIBILITY_ALL) // Слот 1: b1 (Scene)
        .addConstantBufferView(2, 0, D3D12_SHADER_VISIBILITY_ALL) // Слот 2: b2 (Material)
        .addConstantBufferView(3, 0, D3D12_SHADER_VISIBILITY_ALL) // Слот 3: b3 (Lighting)
        .addConstantBufferView(4, 0, D3D12_SHADER_VISIBILITY_ALL) // Слот 4: b4 (Voxel)
        .addConstantBufferView(5, 0, D3D12_SHADER_VISIBILITY_ALL) // Слот 5: b5 (Weather) [NEW]

        // СЛОТ 6 (Был 5): ЕДИНАЯ ТАБЛИЦА SRV
        .beginDescriptorTable(D3D12_SHADER_VISIBILITY_ALL)
// ...
```

### Шаг 5: Добавление хелпера для биндинга (`renderContext.h`)
Чтобы было удобно передавать данные из рендер-пассов на GPU через динамический аллокатор (Bump Allocator).
1. Открой `renderContext.h`.
2. Добавь шаблонный метод, использующий новый элемент Enum'а.

```cpp
template<typename T>
inline void bindWeatherData(rhi::d3d12CommandList& cmdList, const T& data) const {
    // 1. Выделяем временную память в кадре с выравниванием 256
    auto alloc = dynamicBuffers->allocate(frameIndex, sizeof(T), 256);
    
    // 2. Копируем данные из CPU в RAM-маппинг GPU
    memcpy(alloc.cpuAddress, &data, sizeof(T));
    
    // 3. Биндим буфер в конкретный слот Root Signature
    cmdList.getGraphicsCommandList()->SetGraphicsRootConstantBufferView(
        (UINT)rhi::GlobalRootSignatureSlot::WeatherDataCBV, 
        alloc.resource->GetGPUVirtualAddress() + alloc.offset
    );
}
```

### Шаг 6: Использование в Render Pass
Всё готово! Теперь в любом рендер-пассе (внутри лямбды `execute`) можно передать данные:

```cpp
renderer::WeatherData weather = {};
weather.windDirection = { 1.0f, 0.0f, 0.0f };
weather.windSpeed = 15.0f;
weather.rainIntensity = 0.8f;

ctx.bindWeatherData(cmdList, weather);
```