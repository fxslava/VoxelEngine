#pragma once
#include "editor/input/editorShortcuts.h"

#include "editor/panels/isoTileLayout.h"

#include <cstdint>
#include <string>
#include <vector>

namespace editor {

    // One chunk the ray crossed, flattened for display. Free of every engine header so the
    // panel stays a panel -- EditorApp fills these from the compute-side structs.
    struct PickChunkRow {
        float tEnter = 0.0f;
        float tExit  = 0.0f;

        // The marched cell: a chunk at L0, a unit of 2^L chunks at L. macroIdx is that
        // grid's own index, and the anchor is the chunk the cell is filed under -- which
        // is the address every per-chunk oracle in the table was asked at.
        int32_t  cx = 0, cy = 0, cz = 0;
        uint32_t macroIdx = 0;

        int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;
        uint32_t anchorMacroIdx = 0;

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

        // The same neighbourhood the ASCII map shows, typed, for the isometric view.
        std::vector<IsoTileCell> tileCells;
        uint32_t tileRadius = 0;

        // Bumped on every pick. The isometric view rebuilds its projected geometry when
        // this changes and not otherwise -- see PickerPanel::IsoCache.
        uint64_t serial = 0;

        // --- Tool B, the ray ---
        // The cascade Tool B was marched on, and how big one of its cells is. A row's
        // coordinates mean nothing without it: (18,1,15) is a chunk at L0 and a 62.5 m
        // unit at L2.
        uint32_t rayLod        = 0;
        uint32_t raySpanChunks = 1;
        float    rayCellMetres = 0.0f;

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

    // The 3D cursor's readout: one UNIT at one cascade, refreshed every time the cursor
    // moves. A unit at cascade L spans 2^L chunks per axis, so the cursor steps the GROUP
    // grid -- stepping the chunk grid at a coarse cascade would move it a fraction of its
    // own size and it would appear stuck.
    struct PickCursorReadout {
        bool valid = false;

        uint32_t lod = 0;
        int32_t  gx = 0, gy = 0, gz = 0;
        uint32_t gridX = 0, gridY = 0, gridZ = 0;
        uint32_t liveCascades = 0;

        uint32_t unitIdx     = 0;
        uint32_t anchorMacro = 0;
        int32_t  anchorCx = 0, anchorCy = 0, anchorCz = 0;
        uint32_t spanChunks = 1;

        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        float sizeMetres = 0.0f;

        uint32_t csgPrims = 0;

        bool vistaOccupied   = false;
        bool meshedEmpty     = false;
        bool densityResident = false;

        bool     groupStored   = false;
        bool     groupResolved = false;
        uint32_t groupVertices = 0;

        // Every cascade over this volume, asked at its own anchor. "L2: 1250 verts |
        // L1: missing" is the shape of a detail stall, and no bitmask can show it.
        static constexpr uint32_t kCascades = 11;
        bool     cascadeStored[kCascades]   = {};
        bool     cascadeResolved[kCascades] = {};
        uint32_t cascadeVertices[kCascades] = {};
        bool     cascadeDensity[kCascades]  = {};
        bool     cascadeEmpty[kCascades]    = {};
        uint32_t cascadeUnitIdx[kCascades]  = {};

        // What the bake queues are doing about it right now.
        bool queueNeeded     = false;
        bool queueAdding     = false;
        bool queueEvicting   = false;
        bool queueBatching   = false;
        bool queueGuaranteed = false;

        bool     journalKnown     = false;
        uint32_t journalBatched   = 0;
        uint32_t journalPublished = 0;
        uint32_t journalEmpty     = 0;
        uint32_t journalEvicted   = 0;
        uint32_t journalBudgetEvicted = 0;
        uint32_t journalWithheld  = 0;
        uint32_t journalAllocFail = 0;
        uint32_t journalRefused   = 0;
        uint32_t journalVertices  = 0;

        bool     anchorRecordFound = false;
        uint16_t storedMask   = 0;
        uint16_t resolvedMask = 0;

        float    distanceMetres = 0.0f;
        uint32_t desiredLod     = 0;

        std::string plainText;
    };

    // What the panel asks the shell to do with the cursor. Same push-status/pull-request
    // shape the viewport uses -- the panel never touches a cache or a camera.
    struct PickerRequest {
        enum class Kind : uint8_t { None = 0, SetLod, Move, SetCoord, Clear, SetRayLod };

        Kind     kind = Kind::None;
        uint32_t lod  = 0;
        int32_t  dx = 0, dy = 0, dz = 0;
        int32_t  gx = 0, gy = 0, gz = 0;
    };

    // "Picker" -- Tool A and Tool B side by side for one pixel.
    class PickerPanel {
    public:
        void draw(bool* open, const EditorShortcuts& keys);

        void setReadout(const PickReadout& readout) { result = readout; }

        void setCursor(const PickCursorReadout& readout) { cursor = readout; }

        bool consumeRequest(PickerRequest& outRequest);

        bool hasResult() const { return result.valid; }

        // Whether the wireframe is depth-tested against the scene. Pulled by the shell and
        // handed to the renderer, the same way the grid's own settings travel -- the panel
        // owns the preference and knows nothing about a pipeline state.
        bool cursorDepthTest() const { return depthTestCursor; }

    private:
        void drawHeader();
        void drawToolA();
        void drawTileIsometric();
        void drawTileLegend();
        void drawToolB();
        void drawSeams();
        void drawCursor(const EditorShortcuts& keys);
        void drawCursorCaches();

        PickReadout       result;
        PickCursorReadout cursor;
        PickerRequest     request;

        bool showTileMap = true;
        bool showTileIso  = true;

        // THE PROJECTED GEOMETRY, BUILT ONCE PER PICK.
        //
        // Projecting a few hundred cubes is a few thousand multiplies -- nothing next to a
        // frame, but it is the same answer every frame, and ImGui would recompute it on
        // each one because an immediate-mode panel has no memory of its own. This gives it
        // one: the layout is built when its inputs change, and a frame that changes
        // nothing only re-emits it at a new origin.
        IsoLayout iso;

        // What `iso` was built from. Any of these changing invalidates it; nothing else
        // can, because nothing else is an input to the projection.
        uint64_t        isoSerial = 0;
        IsoLayoutParams isoBuiltWith;
        bool            isoBuilt = false;

        void rebuildIsoCache();

        // How big one tile's cube is and how far a cascade lifts it, plus how much of the
        // neighbourhood to draw. Live here rather than as constants because they are the
        // sliders that make the view readable at different radii, and changing any of them
        // has to invalidate the cache.
        IsoLayoutParams isoParams;

        // On by default: an always-on-top wireframe is a Necker cube -- the eye cannot tell
        // which face is nearer, so the box stops reading as a position in the world.
        bool depthTestCursor = true;
        bool onlyInteresting = true;
    };
}
