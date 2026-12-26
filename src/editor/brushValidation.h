#pragma once

namespace editor {
// Opt-in device test. Uses the same dispatch, queues and readback as live
// terrain strokes. Requires a valid native device and the initialized logger.
bool validateBrushKernels(void* device);
}
