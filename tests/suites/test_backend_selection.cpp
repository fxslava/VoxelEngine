#include "editor/backendSelection.h"
#include "core/logger.h"
#include <gtest/gtest.h>

namespace {
    using namespace editor;

    TEST(BackendSelection, AutoUsesCudaOnlyWhenReady) {
        EXPECT_EQ(selectBackend(Backend::Auto, true), Backend::CUDA);
        EXPECT_EQ(selectBackend(Backend::Auto, false), Backend::DX12);
    }

    TEST(BackendSelection, ExplicitChoiceDoesNotChangeSilently) {
        EXPECT_EQ(selectBackend(Backend::DX12, true), Backend::DX12);
        EXPECT_EQ(selectBackend(Backend::DX12, false), Backend::DX12);
        EXPECT_EQ(selectBackend(Backend::CUDA, true), Backend::CUDA);
        EXPECT_FALSE(selectBackend(Backend::CUDA, false).has_value());
    }

    TEST(BackendSelection, RetryOnlyStartupFailuresInAuto) {
        EXPECT_TRUE(retryNative(Backend::Auto, Backend::CUDA, kCudaBootFailed));
        EXPECT_TRUE(retryNative(Backend::Auto, Backend::CUDA, kDllNotFound));
        EXPECT_TRUE(retryNative(Backend::Auto, Backend::CUDA, kModuleNotFound));
        EXPECT_FALSE(retryNative(Backend::Auto, Backend::CUDA, 0));
        EXPECT_FALSE(retryNative(Backend::Auto, Backend::CUDA, 1));
        EXPECT_FALSE(retryNative(Backend::Auto, Backend::DX12, kDllNotFound));
        EXPECT_FALSE(retryNative(Backend::CUDA, Backend::CUDA, kCudaBootFailed));
    }

    TEST(BackendSelection, OnlyKnownCommandLineValuesAreAccepted) {
        EXPECT_EQ(parseBackend(L"auto"), Backend::Auto);
        EXPECT_EQ(parseBackend(L"cuda"), Backend::CUDA);
        EXPECT_EQ(parseBackend(L"dx12"), Backend::DX12);
        EXPECT_EQ(parseBackend(L"dx12-compute"), Backend::DX12);
        EXPECT_FALSE(parseBackend(L"").has_value());
        EXPECT_FALSE(parseBackend(L"gpu").has_value());
    }
}

int main(int argc, char** argv) {
    core::Logger::init();
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
