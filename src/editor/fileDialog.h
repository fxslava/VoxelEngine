#pragma once
#include <string>

namespace editor {
    std::string openFileDialog(void* ownerWindow, const char* title, const char* filter);

    std::string saveFileDialog(void* ownerWindow,
                               const char* title,
                               const char* filter,
                               const char* defaultExtension,
                               const std::string& suggestedName = {});
}
