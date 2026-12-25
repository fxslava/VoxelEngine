#include "compute/svo/cascadePageOwner.h"

#include "core/logger.h"

namespace compute::svo {
    bool CascadePageOwner::initialize(SvoManager* svo, uint32_t lod, IPageEvictionVeto* veto) {
        destroy();
        if (!svo || lod >= SVO_MAX_LODS) return false;

        m_svo  = svo;
        m_lod  = lod;
        m_veto = veto;

        m_gridX = svo->unitGridX(lod);
        m_gridY = svo->unitGridY(lod);
        m_gridZ = svo->unitGridZ(lod);

        if (m_gridX == 0 || m_gridY == 0 || m_gridZ == 0) {
            LOG_ERROR("[CascadePageOwner] Cascade {} has a {}x{}x{} unit grid; it cannot name a "
                      "page table entry and so cannot own pages.",
                      lod, m_gridX, m_gridY, m_gridZ);
            m_svo = nullptr;
            return false;
        }

        m_stats = CascadePageOwnerStats{};
        return true;
    }

    void CascadePageOwner::destroy() {
        m_svo  = nullptr;
        m_veto = nullptr;
        m_resolveState  = nullptr;
        m_observeRevoke = nullptr;
        m_lod = 0;
        m_gridX = m_gridY = m_gridZ = 0;
        m_stats = CascadePageOwnerStats{};
    }

    uint32_t CascadePageOwner::unitIndexOf(PageKey key) const {
        const int32_t x = pageKeyX(key);
        const int32_t y = pageKeyY(key);
        const int32_t z = pageKeyZ(key);

        if (x < 0 || y < 0 || z < 0) return UINT32_MAX;
        if ((uint32_t)x >= m_gridX || (uint32_t)y >= m_gridY || (uint32_t)z >= m_gridZ) {
            return UINT32_MAX;
        }

        return (uint32_t)y * m_gridX * m_gridZ + (uint32_t)z * m_gridX + (uint32_t)x;
    }

    PageKey CascadePageOwner::keyOfUnit(uint32_t unitIndex) const {
        const size_t cells = (size_t)m_gridX * m_gridY * m_gridZ;
        if (unitIndex >= cells) return kInvalidPageKey;

        const uint32_t plane = m_gridX * m_gridZ;
        const uint32_t y = unitIndex / plane;
        const uint32_t rem = unitIndex % plane;
        const uint32_t z = rem / m_gridX;
        const uint32_t x = rem % m_gridX;

        return makePageKey((int32_t)x, (int32_t)y, (int32_t)z, m_lod);
    }

    bool CascadePageOwner::mayEvict(PageKey key) const {
        if (!m_veto) return true;

        const bool allowed = m_veto->mayEvict(key);
        if (!allowed) ++const_cast<CascadePageOwnerStats&>(m_stats).vetoes;
        return allowed;
    }

    void CascadePageOwner::onPageRevoked(PageKey key, uint32_t pageIndex) {
        if (!m_svo) return;

        if (pageKeyLod(key) != m_lod) {
            LOG_ERROR("[CascadePageOwner] Cascade {} was handed a revoke for a cascade-{} key. "
                      "The wrong page table would be stamped and the real entry would keep "
                      "pointing at a page that has been handed to somebody else.",
                      m_lod, pageKeyLod(key));
            ++m_stats.stampFailures;
            return;
        }

        const uint32_t unitIndex = unitIndexOf(key);
        if (unitIndex == UINT32_MAX) {
            LOG_ERROR("[CascadePageOwner] Cascade {} could not place key ({}, {}, {}) in its "
                      "{}x{}x{} unit grid; page {} is being recycled with its entry left "
                      "pointing at it.",
                      m_lod, pageKeyX(key), pageKeyY(key), pageKeyZ(key),
                      m_gridX, m_gridY, m_gridZ, pageIndex);
            ++m_stats.stampFailures;
            return;
        }

        // A planned slot awaiting a layer or provider read has no mapping yet.
        // Never revoke a page which has since been replaced at this coordinate.
        const auto* fine = m_svo->getHostPageTable();
        const uint32_t mapped = m_lod ? m_svo->coarsePageState(m_lod, unitIndex)
                                     : (fine ? fine[unitIndex] : SVO_PAGE_EMPTY);
        if (svoPageIsResident(mapped) && mapped != pageIndex) {
            ++m_stats.stampFailures;
            return;
        }
        if (m_observeRevoke) m_observeRevoke(key, pageIndex);
        if (!svoPageIsResident(mapped)) return;
        const uint32_t state = m_resolveState ? m_resolveState(key) : SVO_PAGE_COMPRESSED;

        if (!m_svo->revokePageEntry(m_lod, unitIndex, state)) {
            ++m_stats.stampFailures;
            return;
        }

        ++m_stats.revokes;
        ++m_stats.byState[state == SVO_PAGE_L2_AVAILABLE ? 1 : 0];
    }

}
