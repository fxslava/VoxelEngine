# --- Root Filter ---
source_group("Root" FILES ${SOURCE_ROOT})

# --- Core Layer ---
source_group("Core" FILES ${SOURCE_CORE})

# --- Scene Layer ---
source_group("Scene" FILES ${SOURCE_SCENE})

# --- Input & Assets ---
source_group("Input" FILES ${SOURCE_INPUT})
source_group("Assets" FILES ${SOURCE_ASSETS})

# --- RHI Layer (Render Hardware Interface) ---
source_group("RHI\\Device" FILES ${SOURCE_RHI_DEVICE})
source_group("RHI\\Memory" FILES ${SOURCE_RHI_MEMORY})
source_group("RHI\\Pipeline" FILES ${SOURCE_RHI_PIPELINE})
source_group("RHI\\Resources" FILES ${SOURCE_RHI_RESOURCES})

# --- Renderer Layer (High-level Pipeline) ---
source_group("Renderer\\Graph" FILES ${SOURCE_RENDERER_GRAPH})
source_group("Renderer\\Passes" FILES ${SOURCE_RENDERER_PASSES})
source_group("Renderer\\Core" FILES ${SOURCE_RENDERER_CORE})

# --- Compute Layer (CUDA & GPGPU) ---
source_group("Compute\\Core"   FILES ${SOURCE_COMPUTE_CORE})
source_group("Compute\\Graph"  FILES ${SOURCE_COMPUTE_GRAPH})
source_group("Compute\\SVO"    FILES ${SOURCE_COMPUTE_SVO})
source_group("Compute\\CUDA"   FILES ${SOURCE_COMPUTE_CUDA})
source_group("Compute\\Debug"  FILES ${SOURCE_COMPUTE_DEBUG})

# --- Kernels & Shaders ---
source_group("Kernels" FILES ${CUDA_KERNELS})
source_group("Shaders" FILES ${HLSL_SHADER_SOURCES})

# --- Third Party (ImGui) ---
source_group("External\\ImGui" FILES ${IMGUI_SOURCES})