#pragma once
#include <entt/entt.hpp>

#include <cstdint>
#include <string>

namespace editor {
    class EditorScene;

    struct CommandContext {
        EditorScene* scene = nullptr;
    };

    class IEditorCommand {
    public:
        virtual ~IEditorCommand() = default;

        virtual const char* name() const = 0;

        virtual bool apply(CommandContext& ctx) = 0;

        virtual bool revert(CommandContext& ctx) = 0;

        virtual bool captureResult(CommandContext& ) { return true; }

        virtual bool mergeWith(const IEditorCommand& ) { return false; }

        virtual uint64_t targetUuid() const { return 0; }
        virtual bool retryable() const { return false; }
    };
}
