#pragma once
namespace rhi {
class graphicsDevice;
class PipelineManager;
class dynamicBufferManager;
class d3d12CommandList;
}
namespace sg {
void render(rhi::graphicsDevice&,rhi::PipelineManager&,rhi::dynamicBufferManager&,rhi::d3d12CommandList&,unsigned);
void shutdown();
}
