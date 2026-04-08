# VoxelCompressor — описание алгоритма

## Обзор

Компрессор кодирует воксельную сетку (набор чанков 32×32×32, каждый воксель — 8-битная плотность) в компактное представление, основанное на **волновом BFS-обходе** от поверхностных сидов. Декодирование — симметричная обратная операция.

Ключевые свойства:
- **Детерминированный** — порядок обхода фиксирован, результат побитово воспроизводим
- **Lossless** — при использовании `Lossless8BitCodec` восстанавливает исходные данные без потерь
- **GPU-первичный** — вся обработка идёт на GPU; CPU только читает счётчики для управления dispatch-ом

---

## Структуры данных

### Vinaigrette («винегрет»)

Основной interleaved-буфер, заполняемый во время BFS. Вокселы расположены в порядке обхода волн: сначала все воксели волны 0, затем волны 1, ... волны N.

```
[seed_0 | seed_1 | ... | seed_S | wave1_0 | wave1_1 | ... | wave1_K | wave2_0 | ...]
 ^--- слой 0 (сиды) ---^  ^--- слой 1 ---^  ^--- слой 2 ---^
```

Каждый элемент хранится как **упакованный байт** в 32-битном uint: 4 вокселя на uint, позиция элемента `i` → `buffer[i/4]`, биты `[(i%4)*8 .. (i%4)*8+7]`.

Два параллельных vinaigrette-буфера:
| Буфер | Содержимое |
|---|---|
| `TopologyMasks` | биты [5:0] — маска из 6 направлений (какие соседи порождены), биты [7:6] — свободны для кодека |
| `PackedValues` | 8-битное значение вокселя |

### Clean-буферы (deinterleaved)

После завершения BFS данные переупорядочиваются в «чистый» формат для хранения и codec-обработки:

```
Матрица ChunkLayerCounts[256][150]:
  ChunkLayerCounts[c][l] = число вокселей чанка c на слое l

Clean layout:
  chunk 0: [слой0 | слой1 | ... | слой149 | padding до кратного 32]
  chunk 1: [слой0 | слой1 | ... | слой149 | padding до кратного 32]
  ...
```

Буферы: `CleanTopologyMasks`, `CleanPackedValues`, `CleanSeedCoords`.

### Счётчики (Counters[8])

| Индекс | Назначение |
|---|---|
| `[0]` | Размер **текущей** BFS-очереди (устанавливается `SetupIndirectArgs`) |
| `[1]` | Размер **следующей** очереди (накапливается `Scan_Global`) |
| `[2]` | Суммарный размер vinaigrette (растёт каждую волну) |
| `[3]` | Число сидов (seed count, фиксируется после Init-фазы) |
| `[4]` | Счётчик ошибок верификации |
| `[5]` | Базовый смещение текущего слоя в vinaigrette (= прежнее значение `[2]`) |
| `[6]` | `ceil(qSize / 1024)` — число групп для `Scan_Local` |
| `[7]` | Размер clean-данных (устанавливается `CalculateStructuredOffsets`) |

---

## Алгоритм кодирования (Encode)

### Фаза 1: Init

**Цель** — найти стартовые воксели (сиды) на поверхности каждого чанка.

```
Dispatch Init_Pass1_Faces: (6 × numChunks) групп по 1024 потока
```

Каждая группа обрабатывает одну грань чанка (6 граней × numChunks). Внутри группы 1024 потока соответствуют сетке 32×32 вокселей грани.

Алгоритм поиска корней компонент связности (label propagation):
1. Каждый твёрдый воксель (VisitedGrid == 1) инициализирует метку = свой индекс
2. Итеративно: каждый воксель берёт минимальную метку среди 4-х соседей → сходится к корню
3. Корень = воксель, у которого метка равна собственному индексу → `isRoot = 1`

Используется `atomicMin` на shared memory + флаг `gs_Changed` для детекции сходимости.

После `Scan_Local` + `Scan_Global` (prefix sum по `LayerChildCounts`) выполняется:

```
Dispatch Init_Pass3_EmitFaces: (6 × numChunks) групп по 1024 потока
```

Корни записываются в очереди `NextLayerQueue` / `NextPackedQueue` и в `SeedCoords` (для декодера). Помечаются как `VisitedGrid = 2`.

### Фаза 2: BFS-цикл (до 150 итераций)

```
for i in [0, MAX_WAVE_LAYERS):
    swap(currentQueue ↔ nextQueue)
    swap(currentPackedQueue ↔ nextPackedQueue)

    GPU: SetupIndirectArgs     → counters[0] = counters[1], counters[1] = 0
    CPU: cuMemcpyDtoH(counters) → читаем qSize = counters[0]
    if qSize == 0: break

    GPU: Encode_Pass1_Masking  (groups = ceil(qSize/64))
    GPU: Scan_Local            (groups = ceil(qSize/1024))
    GPU: Scan_Global           (1 группа)
    GPU: Encode_Pass3_Emit     (groups = ceil(qSize/64))
```

**Encode_Pass1_Masking** (per вокселю в текущей очереди):
- Для каждого из 6 соседей: если сосед не посещён (`VisitedGrid == 1`) и мы — его «мастер»
  (нет другого посещённого соседа с меньшим индексом) → устанавливаем бит в `topologyMask`
- Записываем `topologyMask` в `TopologyMasks[packedIdx]` через `atomicOr`
- `LayerChildCounts[qIdx]` = `popcount(topologyMask)`
- Инкрементируем `ChunkLayerCounts[chunkID][layerIdx]` на `count`

**Scan_Local + Scan_Global** — двухпроходный prefix sum:
- `Scan_Local`: warp-level inclusive scan + накопление `GroupSums`
- `Scan_Global`: sequential scan по `GroupSums` (1 поток), вычисляет `totalSpawned`, добавляет padding до кратного 32, обновляет счётчики

**Encode_Pass3_Emit** (per вокселю):
- Для каждого бита `topologyMask`: записывает соседа в `NextLayerQueue`
- Записывает `PackedMetadata[targetIdx] = physicalIdx | (layerIdx << 24)` — для deinterleave
- Записывает значение вокселя в `PackedValues[targetIdx]` через `atomicOr`
- Помечает соседа как `VisitedGrid = 2`

### Фаза 3: Deinterleave

**Цель** — переупорядочить vinaigrette в chunk-major layout для кодека.

```
GPU: CalculateStructuredOffsets (1 поток)
     → вычисляет BaseOffsets[256][150] и Counters[7] = totalClean

GPU: DeinterleaveData (dispatch1D по totalVol)
     → для каждого элемента vinaigrette читает PackedMetadata
       → извлекает (chunkID, layerID)
       → атомарно записывает в Clean-буферы по адресу BaseOffsets[chunkID][layerID] + localOffset
```

### Фаза 4: Codec (опционально)

```
CPU: totalClean = counters[7]
     deltaBlocks = ceil(totalClean / 32)
     codec->inject(stream, cleanPackedValues, cleanTopologyMasks, counters, deltaBlocks)
```

`Lossless8BitCodec::inject` (ядро с `blockDim=32`):
- Каждый блок обрабатывает 32 смежных «чистых» вокселя
- Разбивает 8-битное значение: `maskBits = val & 0x3`, `payloadBits = val >> 2`
- `maskBits` (2 бита) → прячет в биты [7:6] `TopologyMasks` через `atomicOr`
- `payloadBits` (6 бит × 32 вокселя = 192 бита) → упаковывает в 6 uint32 `PayloadData`

---

## Алгоритм декодирования (Decode)

### DecodeInit

```
1. (если codec) codec->extractToRaw → восстанавливает CleanPackedValues из PayloadData

2. PrepareDecoderVinaigrette:
   CalculateReinterleaveOffsets (1 поток)
     → обратный layout: ReinterleaveOffsets[chunk][layer] = смещение в vinaigrette
       (порядок layer-major вместо chunk-major)
   SymmetricInterleaveData (38400 групп × 64 потока)
     → копирует Clean → Vinaigrette в обратном порядке
     → восстанавливает SeedCoords для слоя 0

3. CPU читает: totalEncodedVoxels = counters[2], seedCount = counters[3]
4. Сбрасывает: counters = {0, seedCount, seedCount, seedCount, 0, 0, 0, 0}
5. ClearDecodedGrid
6. InitDecoder (dispatch1D по seedCount)
   → для каждого сида: читает значение из PackedValues, записывает в DecodedGrid
```

### BFS decode loop

```
for i in [0, MAX_WAVE_LAYERS):
    swap queues
    SetupIndirectArgs → CPU readback
    if qSize == 0: break

    Decode_Pass1_Count  → LayerChildCounts[qIdx] = popcount(topologyMask)
    Scan_Local + Scan_Global
    Decode_Pass3_Emit   → читает PackedValues[targetPackedIdx], пишет в DecodedGrid
                       → заполняет NextLayerQueue для следующей волны
```

**Decode_Pass3_Emit** (per вокселю):
- Для каждого бита `topologyMask`: `targetPackedIdx = Counters[5] + localOffset + localCounter`
- Читает значение: `val = PackedValues[targetPackedIdx]`
- Записывает в DecodedGrid: `atomicOr(&DecodedGrid[childGridIdx/4], val << ...)`

---

## Prefix Scan (Scan_Local / Scan_Global)

Двухпроходный prefix sum для вычисления смещений в следующей волне BFS.

### Scan_Local (1024 потока на группу)

Использует warp-level операции:

```
// Inclusive warp prefix scan через __shfl_up_sync
uint32_t val = count;
for (int off = 1; off < 32; off <<= 1) {
    uint32_t n = __shfl_up_sync(0xFFFFFFFF, val, off);
    if (lane >= off) val += n;
}
waveTotal  = __shfl_sync(0xFFFFFFFF, val, 31);  // последний поток = total
wavePrefix = val - count;                         // exclusive prefix

// Межварповый scan через shared memory gs_WaveSums[32]
if (lane == 31) gs_WaveSums[warp] = waveTotal;
__syncthreads();
// Поток 0 делает sequential scan по gs_WaveSums
// Итоговый offset = wavePrefix + gs_WaveSums[warp]
```

Записывает `LayerLocalOffsets[i]` и `GroupSums[groupID]`.

### Scan_Global (1 поток)

Sequential scan по `GroupSums` → добавляет padding → обновляет `counters[1,2,5,7]`.

---

## Управление очередями (ping-pong)

Два пинг-понг буфера: `{Queue_A, Queue_B}` и `{PackedQueue_A, PackedQueue_B}`.

```
До итерации i:
  currentQueue  = Queue_B  (заполнен предыдущей волной в NextLayerQueue)
  nextQueue     = Queue_A  (пустой, будет заполнен Pass3)

После swap в начале итерации i:
  currentQueue  = Queue_B  → читается Pass1 и Pass3
  nextQueue     = Queue_A  → заполняется Pass3
```

Swap — простая замена указателей на CPU.

---

## Деинтерливинг vs Реинтерливинг

| | Deinterleave (encode) | Re-interleave (decode) |
|---|---|---|
| **Порядок обхода** | vinaigrette → chunk-major | chunk-major → layer-major |
| **Ядро** | `DeinterleaveData` (per element) | `SymmetricInterleaveData` (per matrix cell) |
| **Layout out** | `[ch0: l0,l1,...,l149] [ch1: ...]` | `[l0: ch0,ch1,...] [l1: ch0,ch1,...]` |
| **Padding** | до кратного 32 per chunk | до кратного 32 per layer |

Различие в порядке нужно для разных задач: chunk-major удобен для кодека (обрабатывает один чанк целиком), layer-major — для BFS-декодера (каждая волна обходит элементы одного слоя из всех чанков).

---

## Lossless8BitCodec

### Inject (8 бит → 6 бит payload + 2 бита в маску)

```
Для каждого вокселя i (32 вокселя на блок, blockDim=32):
  val        = CleanPackedValues[i]          // 8 бит
  maskBits   = val & 0x3                     // биты [1:0]
  payloadBits = (val >> 2) & 0x3F            // биты [7:2]

  TopologyMasks[i/4] |= (maskBits << 6) << ((i%4)*8)  // прячем в [7:6]
  
  // Упаковываем 6 бит в непрерывный массив:
  // 32 × 6 бит = 192 бита = 6 uint32
  localBitOffset = threadIdx.x * 6
  gs_payload[localBitOffset/32] |= payloadBits << (localBitOffset%32)
  // + хвост если переваливает через 32-битную границу

PayloadData[blockIdx * 6 + 0..5] = gs_payload[0..5]
```

### ExtractToRaw (обратная операция)

```
Читаем gs_payload[0..5] из PayloadData
Для каждого вокселя i:
  maskBits    = TopologyMasks[i] >> 6 & 0x3
  payloadBits = gs_payload[threadIdx*6/32] >> (threadIdx*6%32) & 0x3F
  val = (payloadBits << 2) | maskBits       // восстанавливаем 8 бит

Собираем 8 uint32 через shared memory → пишем в PackedValues
```

---

## Использование (C++)

```cpp
// Инициализация
VoxelCompressor compressor;
VoxelCompressor::Options opts;
opts.gridX = 16; opts.gridZ = 16;
compressor.initialize(cuda, opts);

// Опциональный кодек
Lossless8BitCodec codec;
codec.initialize(cuda, compressor.m_safePaddedVol);  // m_safePaddedVol через friend или геттер
compressor.codec = &codec;

// Загружаем данные
cuMemcpyHtoD(compressor.originalGrid, hostData, dataSize);

// Кодирование
compressor.encode();
// После encode: codec->payloadData содержит сжатые данные
// compressor.totalEncodedVoxels() — число закодированных вокселей

// Декодирование
compressor.decode();
// Результат в compressor.decodedGrid

// Верификация
int errors = compressor.verify();  // 0 = OK

// Освобождение
codec.destroy();
compressor.destroy();
```

---

## Сложность

| Операция | Сложность | Примечание |
|---|---|---|
| Init (face seeds) | O(faces × 32²) | label propagation сходится за ~32 итерации |
| BFS волна | O(queueSize) | не более `safePaddedVol` элементов |
| Scan per волна | O(queueSize) | warp-level + 1 sequential pass |
| Deinterleave | O(totalVol) | один проход, атомарные записи |
| Reinterleave | O(38400 × maxLayerSize) | 38400 = 256 чанков × 150 слоёв |
| Codec inject/extract | O(totalClean / 32) | 1 блок = 32 вокселя, без атомиков между блоками |

Максимальное число синхронизаций CPU↔GPU за один `encode()`: **150** (по одному `cuStreamSynchronize` + `cuMemcpyDtoH` на итерацию BFS).
