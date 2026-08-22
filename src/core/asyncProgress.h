#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>

namespace core {
    class AsyncProgress {
    public:
        enum class State : uint8_t {
            Idle = 0,
            Running,
            Succeeded,
            Failed,
        };

        AsyncProgress() = default;

        AsyncProgress(const AsyncProgress&) = delete;
        AsyncProgress& operator=(const AsyncProgress&) = delete;

        void reset() {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_status.clear();
            }
            m_phaseBase.store(0.0f, std::memory_order_relaxed);
            m_phaseSpan.store(1.0f, std::memory_order_relaxed);
            m_fraction.store(0.0f, std::memory_order_relaxed);
            m_state.store(State::Idle, std::memory_order_release);
        }

        void begin(std::string label) {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_status = std::move(label);
            }
            m_phaseBase.store(0.0f, std::memory_order_relaxed);
            m_phaseSpan.store(1.0f, std::memory_order_relaxed);
            m_fraction.store(0.0f, std::memory_order_relaxed);
            m_state.store(State::Running, std::memory_order_release);
        }

        void beginPhase(uint32_t index, uint32_t count, std::string label) {
            const float span = count > 0 ? 1.0f / static_cast<float>(count) : 1.0f;
            const float base = count > 0
                             ? std::min(static_cast<float>(index), static_cast<float>(count)) * span
                             : 0.0f;

            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_status = std::move(label);
            }
            m_phaseBase.store(base, std::memory_order_relaxed);
            m_phaseSpan.store(span, std::memory_order_relaxed);
            m_fraction.store(base, std::memory_order_release);
        }

        void setPhaseFraction(float within) {
            const float clamped = std::clamp(within, 0.0f, 1.0f);
            const float base = m_phaseBase.load(std::memory_order_relaxed);
            const float span = m_phaseSpan.load(std::memory_order_relaxed);
            m_fraction.store(std::clamp(base + span * clamped, 0.0f, 1.0f),
                             std::memory_order_release);
        }

        void setFraction(float value) {
            m_fraction.store(std::clamp(value, 0.0f, 1.0f), std::memory_order_release);
        }

        void setStatus(std::string label) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_status = std::move(label);
        }

        void finish(bool succeeded, std::string label) {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_status = std::move(label);
            }
            m_fraction.store(1.0f, std::memory_order_release);
            m_state.store(succeeded ? State::Succeeded : State::Failed,
                          std::memory_order_release);
        }

        float fraction() const { return m_fraction.load(std::memory_order_acquire); }

        State state() const { return m_state.load(std::memory_order_acquire); }

        bool isRunning() const { return state() == State::Running; }

        bool isSettled() const {
            const State current = state();
            return current == State::Succeeded || current == State::Failed;
        }

        bool failed() const { return state() == State::Failed; }

        std::string status() const {
            std::lock_guard<std::mutex> lock(m_mutex);
            return m_status;
        }

    private:
        std::atomic<float> m_fraction{ 0.0f };
        std::atomic<float> m_phaseBase{ 0.0f };
        std::atomic<float> m_phaseSpan{ 1.0f };

        std::atomic<State> m_state{ State::Idle };

        mutable std::mutex m_mutex;
        std::string m_status;
    };

    static_assert(std::atomic<float>::is_always_lock_free,
                  "the render thread samples the fraction every frame and must never wait on a "
                  "worker to publish it");
}
