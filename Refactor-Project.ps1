# Refactor-Project.ps1
Write-Host "Starting AAA Engine Architecture Refactoring..." -ForegroundColor Cyan

# 1. Define the mapping of old files to new locations
$fileMap = @(
    # --- RHI : DEVICE ---
    @{ Old="src/graphics/graphicsDevice.h"; New="src/rhi/device/graphicsDevice.h" },
    @{ Old="src/graphics/graphicsDevice.cpp"; New="src/rhi/device/graphicsDevice.cpp" },
    @{ Old="src/graphics/graphicsSettings.h"; New="src/rhi/device/graphicsSettings.h" },
    @{ Old="src/graphics/d3d12CommandQueue.h"; New="src/rhi/device/d3d12CommandQueue.h" },
    @{ Old="src/graphics/d3d12CommandQueue.cpp"; New="src/rhi/device/d3d12CommandQueue.cpp" },
    @{ Old="src/graphics/d3d12CommandList.h"; New="src/rhi/device/d3d12CommandList.h" },
    @{ Old="src/graphics/d3d12CommandList.cpp"; New="src/rhi/device/d3d12CommandList.cpp" },

    # --- RHI : MEMORY ---
    @{ Old="src/graphics/poolDescriptorAllocator.h"; New="src/rhi/memory/poolDescriptorAllocator.h" },
    @{ Old="src/graphics/poolDescriptorAllocator.cpp"; New="src/rhi/memory/poolDescriptorAllocator.cpp" },
    @{ Old="src/graphics/linearDescriptorAllocator.h"; New="src/rhi/memory/linearDescriptorAllocator.h" },
    @{ Old="src/graphics/linearDescriptorAllocator.cpp"; New="src/rhi/memory/linearDescriptorAllocator.cpp" },
    @{ Old="src/graphics/dynamicBufferManager.h"; New="src/rhi/memory/dynamicBufferManager.h" },
    @{ Old="src/graphics/dynamicBufferManager.cpp"; New="src/rhi/memory/dynamicBufferManager.cpp" },
    @{ Old="src/graphics/stagingManager.h"; New="src/rhi/memory/stagingManager.h" },
    @{ Old="src/graphics/stagingManager.cpp"; New="src/rhi/memory/stagingManager.cpp" },
    @{ Old="src/graphics/bindlessRegistry.h"; New="src/rhi/memory/bindlessRegistry.h" },
    @{ Old="src/graphics/bindlessRegistry.cpp"; New="src/rhi/memory/bindlessRegistry.cpp" },

    # --- RHI : PIPELINE ---
    @{ Old="src/graphics/shaderSystem.h"; New="src/rhi/pipeline/shaderSystem.h" },
    @{ Old="src/graphics/shaderSystem.cpp"; New="src/rhi/pipeline/shaderSystem.cpp" },
    @{ Old="src/graphics/psoSystem.h"; New="src/rhi/pipeline/psoSystem.h" },
    @{ Old="src/graphics/psoSystem.cpp"; New="src/rhi/pipeline/psoSystem.cpp" },
    @{ Old="src/graphics/rootSignatureBuilder.h"; New="src/rhi/pipeline/rootSignatureBuilder.h" },
    @{ Old="src/graphics/rootSignatureBuilder.cpp"; New="src/rhi/pipeline/rootSignatureBuilder.cpp" },
    @{ Old="src/graphics/shaderReflector.h"; New="src/rhi/pipeline/shaderReflector.h" },
    @{ Old="src/graphics/shaderReflector.cpp"; New="src/rhi/pipeline/shaderReflector.cpp" },

    # --- RHI : RESOURCES ---
    @{ Old="src/graphics/gpuResource.h"; New="src/rhi/resources/gpuResource.h" },
    @{ Old="src/graphics/gpuResource.cpp"; New="src/rhi/resources/gpuResource.cpp" },
    @{ Old="src/graphics/gpuTexture.h"; New="src/rhi/resources/gpuTexture.h" },
    @{ Old="src/graphics/gpuTexture.cpp"; New="src/rhi/resources/gpuTexture.cpp" },
    @{ Old="src/graphics/gpuBuffer.h"; New="src/rhi/resources/gpuBuffer.h" },
    @{ Old="src/graphics/gpuBuffer.cpp"; New="src/rhi/resources/gpuBuffer.cpp" },

    # --- RENDERER : GRAPH ---
    @{ Old="src/graphics/renderGraph/rgBuilder.h"; New="src/renderer/graph/rgBuilder.h" },
    @{ Old="src/graphics/renderGraph/rgHandle.h"; New="src/renderer/graph/rgHandle.h" },
    @{ Old="src/graphics/renderGraph/renderGraph.h"; New="src/renderer/graph/renderGraph.h" },
    @{ Old="src/graphics/renderGraph/renderGraph.cpp"; New="src/renderer/graph/renderGraph.cpp" },

    # --- RENDERER : MEMORY ---
    @{ Old="src/graphics/textureDesc.h"; New="src/renderer/memory/textureDesc.h" },
    @{ Old="src/graphics/bufferDesc.h"; New="src/renderer/memory/bufferDesc.h" },
    @{ Old="src/graphics/renderTargetManager.h"; New="src/renderer/memory/renderTargetManager.h" },
    @{ Old="src/graphics/renderTargetManager.cpp"; New="src/renderer/memory/renderTargetManager.cpp" },

    # --- RENDERER : MESH ---
    @{ Old="src/graphics/staticMesh.h"; New="src/renderer/mesh/staticMesh.h" },
    @{ Old="src/graphics/staticMesh.cpp"; New="src/renderer/mesh/staticMesh.cpp" },

    # --- RENDERER : MAIN ---
    @{ Old="src/graphics/dx12Renderer.h"; New="src/renderer/dx12Renderer.h" },
    @{ Old="src/graphics/dx12Renderer.cpp"; New="src/renderer/dx12Renderer.cpp" }
)

# 2. Create directories and move files
Write-Host "Moving files..." -ForegroundColor Yellow
foreach ($map in $fileMap) {
    if (Test-Path $map.Old) {
        $newDir = Split-Path $map.New -Parent
        if (-not (Test-Path $newDir)) {
            New-Item -ItemType Directory -Path $newDir -Force | Out-Null
        }
        Move-Item -Path $map.Old -Destination $map.New -Force
        Write-Host "  Moved: $($map.Old) -> $($map.New)"
    } else {
        Write-Host "  Skip (Not found): $($map.Old)" -ForegroundColor Gray
    }
}

# 3. Delete obsolete interface file
$obsoleteFile = "src/graphics/commandInterfaces.h"
if (Test-Path $obsoleteFile) {
    Remove-Item $obsoleteFile -Force
    Write-Host "Deleted obsolete file: $obsoleteFile" -ForegroundColor Green
}

# 4. Update #include statements and Namespaces in ALL files
Write-Host "Updating #includes and namespaces..." -ForegroundColor Yellow
$allFiles = Get-ChildItem -Path "src" -Recurse -Include *.h, *.cpp

foreach ($file in $allFiles) {
    $content = Get-Content $file.FullName -Raw
    $originalContent = $content

    # Update includes based on our map
    foreach ($map in $fileMap) {
        $oldInclude = $map.Old -replace "^src/", ""
        $newInclude = $map.New -replace "^src/", ""
        
        $oldEscaped = [regex]::Escape($oldInclude)
        $content = $content -replace "`"$oldEscaped`"", "`"$newInclude`""
    }

    # Update namespace declarations based on the folder they are in
    if ($file.FullName -match "src[\\/]rhi") {
        $content = $content -replace "namespace graphics", "namespace rhi"
    } elseif ($file.FullName -match "src[\\/]renderer") {
        $content = $content -replace "namespace graphics", "namespace renderer"
    }

    # Save if changed
    if ($content -cne $originalContent) {
        Set-Content -Path $file.FullName -Value $content -NoNewline
        Write-Host "  Updated: $($file.Name)"
    }
}

# 5. Clean up old empty folders
Write-Host "Cleaning up old folders..." -ForegroundColor Yellow
if (Test-Path "src/graphics/renderGraph") { Remove-Item "src/graphics/renderGraph" -Recurse -Force -ErrorAction SilentlyContinue }
if (Test-Path "src/graphics") { 
    $remaining = Get-ChildItem "src/graphics"
    if ($remaining.Count -eq 0) {
        Remove-Item "src/graphics" -Force 
        Write-Host "  Removed empty src/graphics directory."
    } else {
        Write-Host "  Note: src/graphics not deleted because it still contains files." -ForegroundColor Gray
    }
}

Write-Host "Refactoring complete! Don't forget to update CMakeLists.txt and remove 'override' from d3d12CommandList." -ForegroundColor Green