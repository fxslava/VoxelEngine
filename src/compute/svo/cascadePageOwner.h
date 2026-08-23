#pragma once

#include "compute/svo/cascadeBudgetCoordinator.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <functional>

namespace compute::svo {
    class IPageEvictionVeto {
    public:
        virtual ~IPageEvictionVeto() = default;

        virtual bool mayEvict(PageKey key) const = 0;
    };

    struct CascadePageOwnerStats {
        uint64_t revokes = 0;

        uint64_t stampFailures = 0;

        uint64_t vetoes = 0;

        uint64_t byState[2] = { 0, 0 };
    };

    class CascadePageOwner final : public ICascadePageOwner {
    public:
        using StateResolver  = std::function<uint32_t(PageKey)>;
        using RevokeObserver = std::function<void(PageKey, uint32_t)>;

        bool initialize(SvoManager* svo, uint32_t lod, IPageEvictionVeto* veto = nullptr);
        void destroy();

        bool isReady() const { return m_svo != nullptr; }

        void setEvictionVeto(IPageEvictionVeto* veto) { m_veto = veto; }

        void setEvictionStateResolver(StateResolver resolver) {
            m_resolveState = std::move(resolver);
        }

        void setRevokeObserver(RevokeObserver observer) {
            m_observeRevoke = std::move(observer);
        }

        bool mayEvict(PageKey key) const override;
        void onPageRevoked(PageKey key, uint32_t pageIndex) override;

        uint32_t unitIndexOf(PageKey key) const;
        PageKey  keyOfUnit(uint32_t unitIndex) const;

        uint32_t lod() const { return m_lod; }

        const CascadePageOwnerStats& stats() const { return m_stats; }

    private:
        SvoManager* m_svo = nullptr;
        uint32_t    m_lod = 0;

        IPageEvictionVeto* m_veto = nullptr;
        StateResolver      m_resolveState;
        RevokeObserver     m_observeRevoke;

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        CascadePageOwnerStats m_stats;
    };

}
