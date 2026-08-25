#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace editor {

    // One chunk the ray crossed, flattened for display. Free of every engine header so the
    // panel stays a panel -- EditorApp fills these from the compute-side structs.
    struct PickChunkRow {
        float tEnter = 0.0f;
        float tExit  = 0.0f;

        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t macroIdx = 0;

        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        float enterPoint[3] = { 0.0f, 0.0f, 0.0f };
        std::string enterFace;

        uint32_t csgPrims   = 0;
        uint32_t desiredLod = 0;
        uint32_t finestLod  = 0;

        bool     recordFound  = false;
        uint16_t storedMask   = 0;
        uint16_t resolvedMask = 0;

        // The per-cascade flag string, the same one the [RayPick] log lines carry.
        std::string cascades;

        // The GROUP box at the finest cascade that resolved -- the box the block actually
        // drawn here covers, which is the thing a seam is measured between.
        bool     hasDrawnUnit = false;
        float    unitMin[3] = { 0.0f, 0.0f, 0.0f };
        float    unitMax[3] = { 0.0f, 0.0f, 0.0f };
        uint32_t unitSpanChunks = 0;
    };

    // A boundary between two consecutive chunks whose drawn cascades disagree. This is the
    // seam candidate list: at AABB level a crack can only be where the cascade changes, so
    // the panel names those planes rather than leaving them to be spotted in the table.
    struct PickSeamRow {
        float    t = 0.0f;
        uint32_t fromLod = 0, toLod = 0;
        std::string plane;
        std::string detail;
    };

    struct PickReadout {
        bool valid = false;

        uint32_t pixelX = 0, pixelY = 0, width = 0, height = 0;
        float    ndcX = 0.0f, ndcY = 0.0f;

        float eye[3] = { 0.0f, 0.0f, 0.0f };
        float yaw = 0.0f, pitch = 0.0f, fovY = 0.0f;
        float nearPlane = 0.0f, farPlane = 0.0f, aspect = 0.0f;

        // --- Tool A, the rasterized page at that pixel ---
        bool pageAvailable  = false;
        bool pageIsGeometry = false;
        std::string pageLine;
        uint32_t tilesCovered = 0, tilesTotal = 0;
        std::vector<std::string> tileMap;

        // --- Tool B, the ray ---
        bool  rayHitWorld = false;
        float rayOrigin[3] = { 0.0f, 0.0f, 0.0f };
        float rayDir[3]    = { 0.0f, 0.0f, 0.0f };
        float tNear = 0.0f, tFar = 0.0f;
        uint32_t chunksCrossed = 0;

        std::vector<PickChunkRow> chunks;
        std::vector<PickSeamRow>  seams;

        int32_t firstWithMatter   = -1;
        int32_t firstWithGeometry = -1;

        // Everything above as text, which is what the clipboard button hands over.
        std::string plainText;
    };

    // "Picker" -- Tool A and Tool B side by side for one pixel.
    class PickerPanel {
    public:
        void draw(bool* open);

        void setReadout(const PickReadout& readout) { result = readout; }

        bool hasResult() const { return result.valid; }

    private:
        void drawHeader();
        void drawToolA();
        void drawToolB();
        void drawSeams();

        PickReadout result;

        bool showTileMap = true;
        bool onlyInteresting = true;
    };
}
