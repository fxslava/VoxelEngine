#pragma once
#include <cuda.h>
#include <vector>
#include <bit> // Для std::bit_width (C++20), либо можно написать свой аналог
#include "compute/cudaManager.h"
#include "core/logger.h"

namespace compute::memory {

    class CudaScratchAllocator {
    public:
        // Минимальный размер блока — 256 байт (из-за требований выравнивания CUDA)
        static constexpr size_t MIN_BLOCK_SIZE = 256;
        static constexpr size_t NUM_BUCKETS = 32; // Хватит для размеров вплоть до гигабайтов

        bool initialize(size_t capacityBytes) {
            m_capacity = capacityBytes;
            CUresult res = cuMemAlloc(&m_basePointer, m_capacity);
            if (res != CUDA_SUCCESS) {
                LOG_CRITICAL("[CudaScratchAllocator] OOM! Failed to allocate {} MB", m_capacity / (1024 * 1024));
                return false;
            }
            return true;
        }

        void destroy() {
            if (m_basePointer) {
                cuMemFree(m_basePointer);
                m_basePointer = 0;
            }
            m_offset = 0;
            for (auto& bucket : m_buckets) {
                bucket.clear();
            }
        }

        // Сброс в начале кадра: сбрасываем Арену и очищаем все корзины
        void reset() {
            m_offset = 0;
            for (auto& bucket : m_buckets) {
                bucket.clear();
            }
        }

        // Выделение памяти за O(1)
        CUdeviceptr alloc(size_t size) {
            // 1. Округляем размер до ближайшей степени двойки (минимум 256 байт)
            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            // 2. Проверяем, есть ли уже свободный блок такого размера
            if (!m_buckets[bucketIdx].empty()) {
                CUdeviceptr ptr = m_buckets[bucketIdx].back();
                m_buckets[bucketIdx].pop_back();
                return ptr; // Переиспользуем память!
            }

            // 3. Если свободных блоков нет, выделяем новый кусок из основной Арены
            if (m_offset + allocSize > m_capacity) {
                LOG_ERROR("[CudaScratchAllocator] Арена переполнена! Запрошено {}, свободно {}", allocSize, m_capacity - m_offset);
                return 0; 
            }

            CUdeviceptr ptr = m_basePointer + m_offset;
            m_offset += allocSize;
            return ptr;
        }

        // Освобождение памяти за O(1). 
        // ВАЖНО: size должен быть ровно тем же, что передавался в alloc!
        void free(CUdeviceptr ptr, size_t size) {
            if (!ptr) return;

            size_t allocSize = getAlignedPowerOfTwo(size);
            uint32_t bucketIdx = getBucketIndex(allocSize);

            // Помещаем блок в корзину для переиспользования в этом кадре
            m_buckets[bucketIdx].push_back(ptr);
        }

    private:
        // Вспомогательная функция для округления до степени двойки
        size_t getAlignedPowerOfTwo(size_t size) const {
            size_t s = std::max(size, MIN_BLOCK_SIZE);
            // Если используете стандарт < C++20, используйте битовые сдвиги
            // В C++20 можно так: return std::has_single_bit(s) ? s : std::bit_ceil(s);
            
            s--;
            s |= s >> 1;
            s |= s >> 2;
            s |= s >> 4;
            s |= s >> 8;
            s |= s >> 16;
            s |= s >> 32;
            s++;
            return s;
        }

        // Получаем индекс корзины на основе размера (ожидается, что size — степень двойки)
        uint32_t getBucketIndex(size_t size) const {
            // Вычисляем логарифм по основанию 2
            // std::countr_zero(size) из <bit> делает это моментально на аппаратном уровне
            // Вычитаем 8, так как минимальный блок 2^8 = 256 байт
            return std::countr_zero(size) - 8;
        }

        CUdeviceptr m_basePointer = 0;
        size_t m_capacity = 0;
        size_t m_offset = 0;

        // Корзины для свободных блоков. Индекс массива = log2(size) - 8
        std::vector<CUdeviceptr> m_buckets[NUM_BUCKETS];
    };

} // namespace compute::memory