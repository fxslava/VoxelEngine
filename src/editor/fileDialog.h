#pragma once
#include <string>

namespace editor {

    // ==========================================================================
    // NATIVE FILE DIALOGS
    //
    // Thin wrappers over comdlg32. An editor opens and saves documents, and the
    // shell dialog is the only thing that gives the user their recent places,
    // their network drives and the keyboard behaviour they already know -- an
    // ImGui file browser would be a worse copy of all three.
    //
    // Both return an empty string when the user cancels, which is not an error
    // and is not logged.
    //
    // The dialogs change the process's working directory as a side effect unless
    // told not to, which would silently break every relative asset URI -- hence
    // OFN_NOCHANGEDIR in the implementation.
    // ==========================================================================

    /// `filter` is a comdlg32 double-null-terminated pair list, e.g.
    /// "Scenes\0*.scene\0All files\0*.*\0".
    std::string openFileDialog(void* ownerWindow, const char* title, const char* filter);

    /// `defaultExtension` is appended when the user types a name without one.
    std::string saveFileDialog(void* ownerWindow,
                               const char* title,
                               const char* filter,
                               const char* defaultExtension,
                               const std::string& suggestedName = {});
}
