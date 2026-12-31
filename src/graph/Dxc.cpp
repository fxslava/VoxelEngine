#include "graph/Dxc.h"
#include "core/renderContracts.h"

#include <Windows.h>
#include <bcrypt.h>
#include <d3d12.h>
#include <d3d12shader.h>
#include <dxcapi.h>
#include <wrl/client.h>

#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <nlohmann/json.hpp>

#pragma comment(lib, "dxcompiler.lib")
#pragma comment(lib, "bcrypt.lib")

namespace sg {
namespace {
using Microsoft::WRL::ComPtr;
using std::string;
using View = std::string_view;
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

void checked(HRESULT status, const string& operation) {
    if (FAILED(status))
        throw std::runtime_error("DXC " + operation + " failed (" + std::to_string(status) + ")");
}

void require(bool condition, const string& detail) {
    if (!condition) throw std::runtime_error("Graph shader: " + detail);
}

string digest(View bytes) {
    UCHAR hash[32]{};
    require(bytes.size() <= ULONG_MAX, "Cache input too large");
    auto data = reinterpret_cast<PUCHAR>(const_cast<char*>(bytes.data()));
    require(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, data, ULONG(bytes.size()), hash, sizeof(hash)) >= 0,
            "Cannot hash shader");
    static constexpr char hex[] = "0123456789abcdef";
    string result;
    for (const auto byte : hash) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

string read(const fs::path& file) {
    std::ifstream input(file, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    require(size > 0 && size < 128 * 1024 * 1024, "Missing or invalid " + file.generic_string());
    string bytes(static_cast<size_t>(size), '\0');
    input.seekg(0);
    input.read(bytes.data(), size);
    require(input.good(), "Short read in " + file.generic_string());
    return bytes;
}

void publish(const fs::path& file, View bytes) {
    auto temporary = file;
    temporary += "." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(GetCurrentThreadId()) + ".tmp";
    try {
        std::ofstream output(temporary, std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        output.close();
        fs::rename(temporary, file);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

string compilerIdentity(IDxcCompiler3* compiler) {
    ComPtr<IDxcVersionInfo> version;
    checked(compiler->QueryInterface(IID_PPV_ARGS(&version)), "version query");
    UINT32 major = 0, minor = 0;
    checked(version->GetVersion(&major, &minor), "version");
    // Distinguish hotfixes that share DXC major and minor numbers.
    static const string revision = [] {
        wchar_t path[32768];
        auto module = GetModuleHandleW(L"dxcompiler.dll");
        const auto size = GetModuleFileNameW(module, path, DWORD(std::size(path)));
        require(module && size && size < std::size(path), "Cannot identify dxcompiler.dll");
        return digest(read(path));
    }();
    return std::to_string(major) + "." + std::to_string(minor) + "-" + revision;
}

string invoke(IDxcCompiler3* compiler, IDxcIncludeHandler* includes, View input, string& diagnostics) {
    // Preprocess in DXC to respect include guards and active specializations.
    // Compile that exact snapshot so edits during compilation cannot poison
    // the previously computed cache key.
    DxcBuffer data{input.data(), input.size(), DXC_CP_UTF8};
    std::vector<LPCWSTR> args{L"Graph.hlsl", L"-E", L"Bake", L"-T", L"cs_6_2",
                              L"-enable-16bit-types", L"-O3"};
    if (includes) {
        args.push_back(L"-I");
        args.push_back(L"shaders");
        args.push_back(L"-P");
    }
    ComPtr<IDxcResult> result;
    checked(compiler->Compile(&data, args.data(), UINT32(args.size()), includes, IID_PPV_ARGS(&result)),
            "compile invocation");
    HRESULT status = E_FAIL;
    checked(result->GetStatus(&status), "result status");
    ComPtr<IDxcBlobUtf8> messages;
    if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&messages), nullptr)) && messages)
        diagnostics.append(messages->GetStringPointer(), messages->GetStringLength());
    if (FAILED(status)) throw std::runtime_error(diagnostics.empty() ? "DXC shader compilation failed" : diagnostics);

    ComPtr<IDxcBlob> output;
    checked(result->GetOutput(includes ? DXC_OUT_HLSL : DXC_OUT_OBJECT, IID_PPV_ARGS(&output), nullptr),
            "output");
    require(output && output->GetBufferSize(), "Empty compiler output");
    string bytes(static_cast<const char*>(output->GetBufferPointer()), output->GetBufferSize());
    if (includes && bytes.back() == '\0') bytes.pop_back();
    return bytes;
}

void validateMember(ID3D12ShaderReflectionConstantBuffer& buffer, const char* name,
                    size_t offset, UINT width, Json& metadata) {
    auto* field = buffer.GetVariableByName(name);
    D3D12_SHADER_VARIABLE_DESC variable{};
    D3D12_SHADER_TYPE_DESC type{};
    require(field && SUCCEEDED(field->GetDesc(&variable)) &&
            variable.StartOffset == offset && variable.Size == 4 * width &&
            field->GetType() && SUCCEEDED(field->GetType()->GetDesc(&type)) &&
            type.Type == D3D_SVT_UINT && type.Columns == width && type.Rows == 1,
            string("CPU / HLSL layout mismatch for ") + name);
    metadata["offsets"][name] = variable.StartOffset;
}

Json reflect(IDxcUtils* utils, View dxil, bool preview) {
    DxcBuffer data{dxil.data(), dxil.size(), DXC_CP_ACP};
    ComPtr<ID3D12ShaderReflection> reflection;
    checked(utils->CreateReflection(&data, IID_PPV_ARGS(&reflection)), "reflection");
    D3D12_SHADER_DESC shader{};
    checked(reflection->GetDesc(&shader), "shader description");
    UINT x = 0, y = 0, z = 0;
    reflection->GetThreadGroupSize(&x, &y, &z);
    require(x == (preview ? 8u : 64u) && y == (preview ? 8u : 1u) && z == 1, "Thread group layout mismatch");
    Json metadata = {{"threads", {x, y, z}}, {"bindings", Json::array()}};
    bool push = false, lighting = false, raw = false, output = false;
    for (UINT i = 0; i < shader.BoundResources; ++i) {
        D3D12_SHADER_INPUT_BIND_DESC binding{};
        checked(reflection->GetResourceBindingDesc(i, &binding), "resource binding");
        const string name = binding.Name;
        const auto reg = binding.BindPoint;
        const auto space = binding.Space;
        const bool array = !reg && (!binding.BindCount || binding.BindCount == UINT_MAX);
        metadata["bindings"].push_back({{"name", name}, {"register", reg}, {"space", space},
                                       {"type", UINT(binding.Type)}, {"count", binding.BindCount}});
        bool valid = false;
        if (binding.Type == D3D_SIT_CBUFFER && !space && binding.BindCount == 1) {
            auto* buffer = reflection->GetConstantBufferByName(binding.Name);
            D3D12_SHADER_BUFFER_DESC description{};
            require(buffer && SUCCEEDED(buffer->GetDesc(&description)), "Missing buffer " + name);
            if (name == "PushConstants" && reg == 0) {
                using renderer::PushConstants;
                require(description.Size == sizeof(PushConstants), "Invalid b0 size");
                validateMember(*buffer, "vbIdx", offsetof(PushConstants, vbIdx), 1, metadata);
                validateMember(*buffer, "chunkId", offsetof(PushConstants, chunkId), 1, metadata);
                validateMember(*buffer, "materialId", offsetof(PushConstants, materialId), 1, metadata);
                validateMember(*buffer, "extraData", offsetof(PushConstants, extraData), 1, metadata);
                valid = push = true;
            } else if (name == "LightingData" && reg == 3) {
                require(description.Size <= sizeof(renderer::LightingData), "Invalid b3 size");
                validateMember(*buffer, "graphViews", offsetof(renderer::LightingData, graphViews), 4, metadata);
                valid = lighting = true;
            }
        } else if (binding.Type == D3D_SIT_SAMPLER) {
            valid = !space && binding.BindCount == 1 &&
                    ((name == "linearSampler" && !reg) || (name == "texSampler" && reg == 1));
        } else if (array) {
            if (name == "RawBuffers" && space == 1 && binding.Type == D3D_SIT_BYTEADDRESS)
                valid = raw = true;
            else if (name == "Textures" && !space && binding.Type == D3D_SIT_TEXTURE &&
                     binding.Dimension == D3D_SRV_DIMENSION_TEXTURE2D) valid = true;
            else if (name == "RWTextures" && !space && binding.Type == D3D_SIT_UAV_RWTYPED &&
                     binding.Dimension == D3D_SRV_DIMENSION_TEXTURE2D && preview) valid = output = true;
            else if (name == "RWRawBuffers" && space == 1 && binding.Type == D3D_SIT_UAV_RWBYTEADDRESS &&
                     !preview) valid = output = true;
        }
        require(valid, "Unexpected binding " + name + " at register " + std::to_string(reg) +
                " space " + std::to_string(space));
    }
    require(push && output && (preview || (raw && lighting)), "Missing graph execution bindings");
    return metadata;
}
} // namespace

Binary compile(const string& source) {
    const auto begin = Clock::now();
    const bool preview = source.find("graphPreview.hlsl") != string::npos;
    ComPtr<IDxcUtils> utils;
    ComPtr<IDxcCompiler3> compiler;
    ComPtr<IDxcIncludeHandler> includes;
    checked(DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils)), "utilities");
    checked(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)), "compiler");
    checked(utils->CreateDefaultIncludeHandler(&includes), "include handler");
    const auto version = compilerIdentity(compiler.Get());
    string diagnostics;
    const auto expanded = invoke(compiler.Get(), includes.Get(), source, diagnostics);
    const string options = "Bake cs_6_2 -enable-16bit-types -O3, global binding v1, coating layout v1";
    const auto key = digest(version + "\n" + options + "\n" + expanded);
    const fs::path directory("private/GraphCache");
    auto binary = directory / (key + ".dxil");
    auto manifest = directory / (key + ".json");
    bool hit = false;
    string bytes;
    if (fs::is_regular_file(manifest) && fs::is_regular_file(binary)) {
        try {
            auto record = Json::parse(read(manifest));
            bytes = read(binary);
            if (record.at("key") == key && record.at("checksum") == digest(bytes)) {
                reflect(utils.Get(), bytes, preview);
                hit = true;
            }
        } catch (const std::exception&) {
            // A missing, partial or stale derived entry is rebuilt below.
        }
    }
    if (!hit) {
        bytes = invoke(compiler.Get(), nullptr, expanded, diagnostics);
        auto record = reflect(utils.Get(), bytes, preview);
        record["key"] = key;
        record["compiler"] = version;
        record["options"] = options;
        record["checksum"] = digest(bytes);
        try {
            fs::create_directories(directory);
            publish(directory / (key + ".hlsl"), expanded);
            publish(binary, bytes);
            publish(manifest, record.dump(2));
        } catch (const std::exception& error) {
            diagnostics += string("Cache write failed: ") + error.what();
        }
    }
    Binary result;
    result.dxil.assign(bytes.begin(), bytes.end());
    std::ostringstream status;
    status << (hit ? "hit " : "miss ") << key << " "
           << std::chrono::duration<double, std::milli>(Clock::now() - begin).count() << " ms";
    if (!diagnostics.empty()) status << '\n' << diagnostics;
    result.status = status.str();
    return result;
}

} // namespace sg
