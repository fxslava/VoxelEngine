#include "editor/bootTask.h"

#include "core/logger.h"

#include <chrono>

namespace editor {
    bool BootTask::start(core::AsyncProgress* progress, std::function<void()> onThreadEnter) {
        if (isRunning()) {
            LOG_WARN("[BootTask] A startup pass is already running; refusing to start another.");
            return false;
        }

        if (m_thread.joinable()) m_thread.join();

        m_progress = progress;
        m_onThreadEnter = std::move(onThreadEnter);

        m_ok.store(true, std::memory_order_release);
        m_finished.store(false, std::memory_order_release);
        m_failedStep.clear();

        if (m_progress) m_progress->begin("Starting up");

        m_running.store(true, std::memory_order_release);
        m_thread = std::thread([this] { run(); });
        return true;
    }

    void BootTask::run() {
        if (m_onThreadEnter) m_onThreadEnter();

        const auto began = std::chrono::steady_clock::now();

        const uint32_t total = static_cast<uint32_t>(m_steps.size());
        for (uint32_t i = 0; i < total; ++i) {
            if (m_progress) m_progress->beginPhase(i, total, m_steps[i].first);

            const auto stepBegan = std::chrono::steady_clock::now();
            core::AsyncProgress local;
            core::AsyncProgress& reporter = m_progress ? *m_progress : local;

            // Report startup exceptions through the normal failure path so
            // the UI can close the splash and show the diagnostics.
            bool ok = false;
            try {
                ok = !m_steps[i].second || m_steps[i].second(reporter);
            } catch (const std::exception& e) {
                LOG_ERROR("[BootTask] {}: {}", m_steps[i].first, e.what());
            }
            const auto stepMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - stepBegan).count();

            LOG_INFO("[BootTask] {} -- {} in {} ms.", m_steps[i].first,
                     ok ? "done" : "FAILED", stepMs);

            if (!ok) {
                m_failedStep = m_steps[i].first;
                m_ok.store(false, std::memory_order_release);
                break;
            }
        }

        const auto totalMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - began).count();

        LOG_INFO("[BootTask] Startup pass finished in {} ms; the frame loop was live throughout.",
                 totalMs);

        m_finished.store(true, std::memory_order_release);
        m_running.store(false, std::memory_order_release);
    }

    bool BootTask::poll() {
        if (!m_finished.load(std::memory_order_acquire)) return false;
        if (m_thread.joinable()) m_thread.join();

        m_finished.store(false, std::memory_order_release);
        return true;
    }

    void BootTask::join() {
        if (m_thread.joinable()) m_thread.join();
        m_running.store(false, std::memory_order_release);
        m_finished.store(false, std::memory_order_release);
    }
}
