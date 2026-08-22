#pragma once

#include "core/asyncProgress.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace editor {
    class BootTask {
    public:
        using Step = std::function<bool(core::AsyncProgress&)>;

        BootTask() = default;
        ~BootTask() { join(); }

        BootTask(const BootTask&) = delete;
        BootTask& operator=(const BootTask&) = delete;

        void addStep(std::string label, Step step) {
            m_steps.push_back({ std::move(label), std::move(step) });
        }

        bool start(core::AsyncProgress* progress, std::function<void()> onThreadEnter = {});

        bool isRunning() const { return m_running.load(std::memory_order_acquire); }

        bool poll();

        bool succeeded() const { return m_ok.load(std::memory_order_acquire); }

        const std::string& failedStep() const { return m_failedStep; }

        void join();

    private:
        void run();

        std::vector<std::pair<std::string, Step>> m_steps;

        std::thread m_thread;

        std::atomic<bool> m_running{ false };
        std::atomic<bool> m_finished{ false };
        std::atomic<bool> m_ok{ true };

        std::string m_failedStep;

        core::AsyncProgress* m_progress = nullptr;

        std::function<void()> m_onThreadEnter;
    };
}
