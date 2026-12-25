#include "editor/panels/toroidalCacheLayout.h"

#include "core/pageIdFeedback.h"

#include <algorithm>
#include <cmath>

namespace editor {
    namespace {
        // World units across one SECTOR at this cascade. sectorEdge units per sector, and
        // (1 << lod) LOD0 chunks per unit -- the second factor is the one that keeps the
        // eleven windows nested instead of coincident. See the note in the header.
        float sectorWorldSpan(const ToroidalCacheView& view, uint32_t lod) {
            return static_cast<float>(view.sectorEdge)
                 * static_cast<float>(1u << lod)
                 * view.chunkSpan;
        }

        // Cold blue -> hot yellow over the container sizes actually present. Normalised
        // against the batch rather than against a constant: containers run from a few KiB
        // to ~745 KiB and a fixed ceiling puts every real scene in the bottom fifth.
        DirectX::XMFLOAT4 heatColour(float t, float alpha) {
            t = std::clamp(t, 0.0f, 1.0f);
            return DirectX::XMFLOAT4(std::clamp(t * 1.8f, 0.0f, 1.0f),
                                     std::clamp(t * 1.1f + 0.15f, 0.0f, 1.0f),
                                     std::clamp(1.0f - t * 1.4f, 0.0f, 1.0f),
                                     alpha);
        }

        // A hash, so two cells holding ONE sector index come out the same colour. That is
        // the whole point of the mode: a duplicate is invisible in every other view
        // because both entries are individually valid.
        DirectX::XMFLOAT4 hashColour(uint64_t key, float alpha) {
            uint64_t h = key * 0x9E3779B97F4A7C15ull;
            h ^= (h >> 29);
            h *= 0xBF58476D1CE4E5B9ull;
            h ^= (h >> 32);

            const auto channel = [&](uint32_t shift) {
                return 0.35f + 0.65f * (float)((h >> shift) & 0xFFu) / 255.0f;
            };
            return DirectX::XMFLOAT4(channel(0), channel(8), channel(16), alpha);
        }
    }

    DirectX::XMFLOAT4 toroidalCascadeColour(uint32_t lod, uint32_t cascades, float alpha) {
        float rgb[3] = {};
        core::pageIdCascadeColour(lod, cascades, rgb);
        return DirectX::XMFLOAT4(rgb[0], rgb[1], rgb[2], alpha);
    }

    bool toroidalPassesLodFilter(const ToroidalCacheSettings& settings, uint32_t lod) {
        return settings.lodFilter < 0 || static_cast<uint32_t>(settings.lodFilter) == lod;
    }

    bool toroidalPassesSlice(ToroidalSliceMode mode, const DirectX::XMFLOAT3& boxMin,
                             const DirectX::XMFLOAT3& boxMax,
                             const DirectX::XMFLOAT3& camera) {
        switch (mode) {
            // XY is the plane the camera stands in looking along Z, so the slab it cuts is
            // constant Z.
            case ToroidalSliceMode::PlaneXY:
                return camera.z >= boxMin.z && camera.z <= boxMax.z;
            case ToroidalSliceMode::PlaneXZ:
                return camera.y >= boxMin.y && camera.y <= boxMax.y;
            case ToroidalSliceMode::Volume:
            default:
                return true;
        }
    }

    // ---- projection ------------------------------------------------------------------

    void toroidalCellBounds(const ToroidalCacheView& view, uint32_t lod,
                            int32_t sx, int32_t sy, int32_t sz, float scale,
                            DirectX::XMFLOAT3& outMin, DirectX::XMFLOAT3& outMax) {
        const float span = sectorWorldSpan(view, lod);

        const float lo[3] = {
            view.worldMin.x + static_cast<float>(sx) * span,
            view.worldMin.y + static_cast<float>(sy) * span,
            view.worldMin.z + static_cast<float>(sz) * span,
        };

        // Shrunk about the cell's own CENTRE, not its corner: shrinking about the corner
        // walks the whole clipmap toward the world origin as the scale comes down, which
        // reads as a misalignment that is not there.
        const float inset = span * (1.0f - std::clamp(scale, 0.05f, 1.0f)) * 0.5f;

        outMin = DirectX::XMFLOAT3(lo[0] + inset, lo[1] + inset, lo[2] + inset);
        outMax = DirectX::XMFLOAT3(lo[0] + span - inset,
                                   lo[1] + span - inset,
                                   lo[2] + span - inset);
    }

    void toroidalWindowBounds(const ToroidalCacheView& view, const ToroidalWindowRow& window,
                              DirectX::XMFLOAT3& outMin, DirectX::XMFLOAT3& outMax) {
        const float span = sectorWorldSpan(view, window.lod);

        outMin = DirectX::XMFLOAT3(
            view.worldMin.x + static_cast<float>(window.originSx) * span,
            view.worldMin.y + static_cast<float>(window.originSy) * span,
            view.worldMin.z + static_cast<float>(window.originSz) * span);

        const float extent = static_cast<float>(window.dimSectors) * span;
        outMax = DirectX::XMFLOAT3(outMin.x + extent, outMin.y + extent, outMin.z + extent);
    }

    renderer::DebugBoxSettings buildToroidalDebugBoxes(const ToroidalCacheView& view,
                                                       const ToroidalCacheSettings& settings,
                                                       const DirectX::XMFLOAT3& camera) {
        renderer::DebugBoxSettings out;
        out.depthTest = settings.depthTest;
        out.thickness = settings.thickness;

        if (!settings.open || !view.available) return out;

        // The heat map's ceiling is the largest container ON SCREEN after filtering, so
        // isolating a cascade re-normalises to that cascade instead of leaving it uniformly
        // cold under LOD0's much larger containers.
        uint64_t largest = 1;
        if (settings.color == ToroidalColorMode::Bytes) {
            for (const ToroidalCellRow& cell : view.cells) {
                if (!toroidalPassesLodFilter(settings, cell.lod)) continue;
                largest = std::max(largest, cell.bytes);
            }
        }

        if (settings.drawWindows) {
            out.wireframe.reserve(view.windows.size());

            for (const ToroidalWindowRow& window : view.windows) {
                if (!toroidalPassesLodFilter(settings, window.lod)) continue;
                if (window.dimSectors == 0) continue;

                renderer::DebugBox box;
                toroidalWindowBounds(view, window, box.min, box.max);

                if (!toroidalPassesSlice(settings.slice, box.min, box.max, camera)) continue;

                // The OUTLINE is always cascade-coloured whatever the cell colour mode is.
                // It is the thing being located, and a window whose colour changed with the
                // fill mode would be unidentifiable between two screenshots.
                box.color = toroidalCascadeColour(window.lod, view.cascades, 1.0f);
                out.wireframe.push_back(box);
            }
        }

        if (settings.drawCells) {
            out.solid.reserve(view.cells.size());

            for (const ToroidalCellRow& cell : view.cells) {
                if (!toroidalPassesLodFilter(settings, cell.lod)) continue;

                renderer::DebugBox box;
                toroidalCellBounds(view, cell.lod, cell.sx, cell.sy, cell.sz,
                                   settings.cellScale, box.min, box.max);

                if (!toroidalPassesSlice(settings.slice, box.min, box.max, camera)) continue;

                switch (settings.color) {
                    case ToroidalColorMode::Bytes:
                        box.color = heatColour(static_cast<float>(cell.bytes)
                                                   / static_cast<float>(largest),
                                               settings.fillAlpha);
                        break;
                    case ToroidalColorMode::SectorId:
                        box.color = hashColour(cell.key ? cell.key : cell.sectorIndex,
                                               settings.fillAlpha);
                        break;
                    case ToroidalColorMode::Cascade:
                    default:
                        box.color = toroidalCascadeColour(cell.lod, view.cascades, settings.fillAlpha);
                        break;
                }

                out.solid.push_back(box);
            }
        }

        out.enabled = !out.empty();
        return out;
    }

    // ---- the All-LODs overlay's arithmetic ---------------------------------------

    ToroidalLod0Span toroidalWindowInLod0Sectors(const ToroidalWindowRow& window) {
        ToroidalLod0Span span;

        const int32_t origin[3] = { window.originSx, window.originSy, window.originSz };
        const int32_t dim       = static_cast<int32_t>(window.dimSectors);

        for (uint32_t axis = 0; axis < 3; ++axis) {
            span.lo[axis] = toroidalToLod0Sector(origin[axis], window.lod);

            // The FAR CORNER projected, not the near corner plus a projected width. They
            // are the same integer here and they stop being the same the moment dim is not
            // a whole number of anything -- and this is the half that has to stay exact,
            // because it is the face a crack opens on.
            span.hi[axis] = toroidalToLod0Sector(origin[axis] + dim, window.lod);
        }
        return span;
    }

    bool toroidalWindowEncloses(const ToroidalWindowRow& coarse, const ToroidalWindowRow& fine,
                                uint32_t& outAxis, int& outSide) {
        // An empty window encloses nothing and is enclosed by nothing; saying "crack"
        // about a cascade that is simply switched off would cry wolf on every startup
        // frame before the windows are placed.
        if (coarse.dimSectors == 0 || fine.dimSectors == 0) return true;

        const ToroidalLod0Span c = toroidalWindowInLod0Sectors(coarse);
        const ToroidalLod0Span f = toroidalWindowInLod0Sectors(fine);

        for (uint32_t axis = 0; axis < 3; ++axis) {
            if (c.lo[axis] > f.lo[axis]) { outAxis = axis; outSide = -1; return false; }
            if (c.hi[axis] < f.hi[axis]) { outAxis = axis; outSide = +1; return false; }
        }
        return true;
    }

}
