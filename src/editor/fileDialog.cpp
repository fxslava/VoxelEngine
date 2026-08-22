#include "editor/fileDialog.h"

#include <windows.h>
#include <commdlg.h>

#include <cstring>

namespace {
    void seedFileName(char (&buffer)[MAX_PATH], const std::string& suggestion) {
        buffer[0] = '\0';
        if (suggestion.empty()) return;

        const size_t length = (suggestion.size() < MAX_PATH - 1) ? suggestion.size() : MAX_PATH - 1;
        std::memcpy(buffer, suggestion.data(), length);
        buffer[length] = '\0';
    }

    OPENFILENAMEA makeDialog(void* ownerWindow,
                             char (&fileName)[MAX_PATH],
                             const char* title,
                             const char* filter) {
        OPENFILENAMEA dialog = {};
        dialog.lStructSize = sizeof(dialog);
        dialog.hwndOwner   = static_cast<HWND>(ownerWindow);
        dialog.lpstrFile   = fileName;
        dialog.nMaxFile    = MAX_PATH;
        dialog.lpstrFilter = filter;
        dialog.nFilterIndex = 1;
        dialog.lpstrTitle  = title;

        dialog.Flags = OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER;
        return dialog;
    }
}

namespace editor {
    std::string openFileDialog(void* ownerWindow, const char* title, const char* filter) {
        char fileName[MAX_PATH] = {};

        OPENFILENAMEA dialog = makeDialog(ownerWindow, fileName, title, filter);
        dialog.Flags |= OFN_FILEMUSTEXIST;

        if (!GetOpenFileNameA(&dialog)) return {};
        return fileName;
    }

    std::string saveFileDialog(void* ownerWindow,
                               const char* title,
                               const char* filter,
                               const char* defaultExtension,
                               const std::string& suggestedName) {
        char fileName[MAX_PATH] = {};
        seedFileName(fileName, suggestedName);

        OPENFILENAMEA dialog = makeDialog(ownerWindow, fileName, title, filter);
        dialog.lpstrDefExt = defaultExtension;
        dialog.Flags |= OFN_OVERWRITEPROMPT;

        if (!GetSaveFileNameA(&dialog)) return {};
        return fileName;
    }
}
