#pragma once

#include "editor/panels/toroidalCacheLayout.h"

namespace editor {
    // THE BITSTREAM CLIPMAP, AS A PICTURE.
    //
    // Eleven nested toroidal windows over one world, each addressed in its OWN units, is a
    // structure that reads perfectly well in a log line and not at all in the head. This
    // panel exists because the failure mode that matters -- a cascade's window sitting
    // somewhere the traversal never looks -- leaves every pointer valid, every counter
    // plausible, and only the picture wrong.
    //
    // ⚠️ THE COMPRESSED CACHE ONLY. GpuBitstreamCache holds variable-length containers
    // addressed by SECTOR; ToroidalPageCache holds 32 KiB decoded pages addressed by UNIT.
    // They are two clipmaps with two dimensions and two origins, and a view that drew both
    // could not say which of them was misaligned. See snapshotBitstreamWindows().
    //
    // The panel owns no engine pointer, the same as every other panel here: the shell
    // pushes a flattened snapshot in and pulls the view settings back out. Everything it
    // does that is not ImGui lives in toroidalCacheLayout.h, where it can be asserted.
    class ToroidalCachePanel {
    public:
        void setView(ToroidalCacheView view) { data = std::move(view); }
        const ToroidalCacheView& view() const { return data; }

        // Nothing is snapshotted while the window is shut -- the walk is a few hundred
        // cells, cheap per frame and pure waste when nobody is looking.
        bool wantsSnapshot() const { return settings.open; }

        bool* openFlag() { return &settings.open; }

        // Opened from the command line rather than the menu, so an unattended run can
        // exercise the snapshot, the projection and the pass.
        void open(ToroidalSliceMode slice, ToroidalColorMode color, int lod) {
            settings.open  = true;
            settings.slice = slice;
            settings.color = color;
            settings.lodFilter = lod;
        }

        void render();

        const ToroidalCacheSettings& state() const { return settings; }

    private:
        ToroidalCacheView     data;
        ToroidalCacheSettings settings;
    };
}
