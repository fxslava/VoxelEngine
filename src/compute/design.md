# 📄 Technical Design Document (TDD): CUDA-DX12 Simulation Engine

> ## ⚠️ HISTORICAL — April 2026. Scope has narrowed to one subsystem.
>
> When this was written the engine *was* the Lagrangian particle graph described below. It is
> now one small subsystem of it: `src/compute/` is ~38 kLOC, and `src/compute/svo/` — the CSG,
> paging, codec, meshing and vista stack — is nearly all of it. §5 lists "Sparse Voxel Octree
> (SVO)" as a *planned extension*; it is the engine.
>
> **For the current architecture, read [`docs/architecture/`](../../docs/architecture/README.md).**
> What is still true here is the `SimGraph` / `iSimNode` / CUDA Graphs design in §3.2 and §3.3,
> which the particle path still uses unchanged.
>
> **Corrections, verified at `d04448a`:**
>
> | this document | the code |
> |---|---|
> | `graph/nodes/emitterNode.h`, `forcesNode.h`, `collisionNode.h` | nine PascalCase nodes: `Emitter`, `Collision`, `Compaction`, `Erosion`, `ErosionEmitter`, `Extraction`, `Kinematics`, `MarchingCubes`, `ThermalErosion`. **There is no `ForcesNode`** — `KinematicsNode` took that role |
> | `src/scene/components/simComponents.h` | `src/scene/simComponents.h` |
> | `ParticleSoA` | `ParticleSlice` (`contracts/simContracts.h`) |
> | `LagrangianSimulationComponent` owns DX12 buffers and `CUexternalMemory` | it is three fields — `{ graphId, SimDataBundle, isGraphBaked }`. Particle memory comes from `CudaParticlePool`, a bump allocator inside `SimulationEngine` |
> | `simEngine.update(registry, dt)` | `update(registry, dt, waitValue, signalValue)` — the fence values are part of the call |
> | §5: "Heightmap Interop" planned | heightmaps are **purged engine-wide**; `SvoManager::initGlobalCanvas` refuses unconditionally, because a heightfield has no CPU-side bound and a world holding one cannot be culled against its AST exactly |
> | §4: `core::Engine::run()` is the frame loop | it still exists, but **`EditorApp` is the real composition root** — `core::Engine` never drives the geometry cache |

## 1. Обзор архитектуры (Overview)
Система представляет собой высокопроизводительный графовый движок симуляции частиц (Lagrangian GPU Particles), построенный на базе **CUDA Graphs** и интегрированный с **DirectX 12** через механизм Zero-Copy памяти (NT Handles). 

Ключевые архитектурные решения:
* **Struct of Arrays (SoA):** Данные частиц хранятся в раздельных массивах (positions, velocities) для обеспечения коалесцированного доступа к памяти (coalesced memory access) в CUDA.
* **CUDA Graphs API:** Узлы симуляции не запускаются процессором по отдельности. Вместо этого они компилируются в единую топологию (`CUgraphExec`), которая отправляется на GPU за один вызов CPU.
* **ECS Integration:** Симуляционные данные привязаны к сущностям (Entities) через EnTT, что позволяет инкапсулировать DX12-ресурсы и их CUDA-проекции в компонентах. 

---

## 2. Структура каталогов и пространств имен
Код строго разделен на слои: драйверный API, контракты данных, логика графов, компоненты сцены и глобальный оркестратор.

```text
src/
├── compute/                         # namespace compute
│   ├── cudaManager.h / .cpp         # Обертка Driver API (CUDA 13+, Delay Load, Interop)
│   ├── simulationEngine.h / .cpp    # Глобальный оркестратор (обход ECS, синхронизация)
│   │
│   ├── contracts/
│   │   └── simContracts.h           # POD-структуры: ParticleSoA, EnvironmentPayload
│   │
│   └── graph/
│       ├── iSimNode.h               # Интерфейс узла для сборки CUgraphNode
│       ├── simGraph.h / .cpp        # Контейнер для CUgraph и узлов
│       └── nodes/
│           ├── emitterNode.h        # Спавн частиц
│           ├── forcesNode.h         # Применение гравитации/шума
│           └── collisionNode.h      # Коллизии с Heightmap/SDF
│
├── scene/                           # namespace scene
│   └── components/
│       └── simComponents.h          # LagrangianSimulationComponent
```

---

## 3. Описание слоев и контрактов

### 3.1. Слой данных (Data Contracts)
`src/compute/contracts/simContracts.h`
Чистые POD-структуры, которые используются как в C++ хост-коде, так и в `.cu` ядрах устройства.

* **`ParticleSoA`**: Содержит сырые указатели `CUdeviceptr` на массивы позиций и скоростей, а также счетчики частиц.
* **`EnvironmentPayload`**: Инкапсулирует данные о внешнем мире, передаваемые в симуляцию. Включает `CUtexObject` для аппаратного чтения карты высот и параметры трансформации.

### 3.2. Слой Графа (Graph Layer)
`src/compute/graph/`
Отвечает за формирование и компиляцию пайплайна вычислений.

* **`iSimNode`**: Абстрактный узел. Содержит функцию `buildGraphNode(...)`, которая возвращает `CUgraphNode`. Узел отвечает за привязку своего CUDA-ядра к текущему графу с учетом зависимостей (dependencies).
* **`SimGraph`**: Контейнер узлов. 
    * Имеет метод `bake()`, который строит `CUgraph` и компилирует его в `CUgraphExec`.
    * Имеет метод `launch(CUstream)`, отправляющий весь граф на выполнение с минимальным CPU-overhead.

### 3.3. Слой ECS (ECS Layer)
`src/scene/components/simComponents.h`
Связующее звено между сущностью на сцене, графическим конвейером DX12 и вычислительным конвейером CUDA.

* **`LagrangianSimulationComponent`**:
    * Владеет DX12-ресурсами (`rhi::gpuBuffer` для позиций и скоростей).
    * Владеет CUDA-хэндлами (`CUexternalMemory`) для корректной очистки памяти.
    * Содержит инстанс `compute::SimGraph`, специфичный для данной сущности.

### 3.4. Оркестратор (Simulation Engine)
`src/compute/simulationEngine.h`
Системный менеджер, живущий на уровне `core::Engine`. Координирует работу всех симуляционных компонентов и управляет барьерами синхронизации.

* **Обязанности:**
    1.  Ожидание завершения графических команд DX12 (через Shared `ID3D12Fence`).
    2.  Итерация по `entt::registry` для поиска всех `LagrangianSimulationComponent`.
    3.  Обновление `EnvironmentPayload` (например, если карта высот деформировалась).
    4.  Вызов `graph.launch()` для каждого активного компонента в основном `CUstream`.
    5.  Сигнализация DX12 о том, что вычислительный шаг завершен и позиции частиц можно рендерить.

---

## 4. Жизненный цикл кадра (Execution Flow)

В основном цикле `core::Engine::run()` последовательность выполнения выглядит следующим образом:

1.  **CPU Update:** `currentScene->update(dt)` обновляет трансформации и логику игры.
2.  **GPU Compute (CUDA):** `simEngine.update(registry, dt)`
    * Синхронизируется с DX12.
    * Запускает предкомпилированные `CUgraphExec` для каждой системы частиц.
    * Частицы перемещаются в разделяемой VRAM (Zero-Copy).
3.  **GPU Render (DX12):** `renderer.render(registry)`
    * Читает те же самые буферы позиций через SRV (Shader Resource View).
    * Отрисовывает частицы (через Compute-шейдеры или пайплайн растеризации).

---

## 5. Планы по расширению (Extensibility)

* **Heightmap Interop:** Реализация функции импорта 2D-текстур DX12 в массивы CUDA (`cuExternalMemoryGetMappedMipmappedArray`) и создание `CUtexObject`.
* **Сортировка по сетке (Spatial Hashing):** Добавление `SortNode` и `HashNode` для реализации SPH-симуляций (коллизии частиц друг с другом).
* **Sparse Voxel Octree (SVO):** Расширение `EnvironmentPayload` для передачи структуры вокселей с целью реализации сложных 3D-коллизий.