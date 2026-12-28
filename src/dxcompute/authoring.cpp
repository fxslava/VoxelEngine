#include "dxcompute/authoring.h"
#include "core/resourceTrace.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace dxcompute {
using namespace compute::svo;
namespace {
    void checkAuthoring(HRESULT result) {
        if (FAILED(result)) throw std::runtime_error("DX12 authoring failure " + std::to_string(result));
    }
}

void Authoring::initialize(ID3D12Device* device, Provider& provider, const entt::registry& scene) {
    evaluator_.initialize(device, scene);
    create(device, provider);
}

void Authoring::initialize(ID3D12Device* device, Provider& provider, const std::filesystem::path& scene) {
    evaluator_.initialize(device, scene);
    create(device, provider);
}

void Authoring::create(ID3D12Device* device, Provider& provider) {
    provider_ = &provider;
    evaluator_.setProvider(provider_);
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    checkAuthoring(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue_)));
    checkAuthoring(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator_)));
    checkAuthoring(device->CreateCommandList(0, desc.Type, allocator_.Get(), nullptr, IID_PPV_ARGS(&list_)));
    checkAuthoring(list_->Close());
    checkAuthoring(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)));
    auto make = [&](auto& buffer, size_t bytes, bool readback) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC resource{};
        resource.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        resource.Width = bytes;
        resource.Height = resource.SampleDesc.Count = 1;
        resource.DepthOrArraySize = resource.MipLevels = 1;
        resource.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (!readback) resource.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        checkAuthoring(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &resource,
            readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON,
            nullptr, IID_PPV_ARGS(&buffer)));
        resourceTrace::track(buffer.Get(), "Authoring");
    };
    stats_.gpuBytes = (Scratch + 7) * Stride;
    make(pool_, stats_.gpuBytes, false);
    make(readback_, (Levels+1) * Stride, true);
    result_.resize(Levels * Provider::pageBytes);
    stats_.stagingBytes = result_.size() + (Levels+1) * Stride;
}

void Authoring::refresh(const entt::registry& scene) {
    // The evaluator's upload is immutable until the submitted transaction ends.
    if (idle()) evaluator_.refresh(scene);
}

bool Authoring::enqueue(DensityDab dab) {
    if (!provider_ || cancelled_ || jobs_.size() >= MaxQueued) {
        ++stats_.backpressure;
        return false;
    }
    const auto& w = evaluator_.config();
    if (!(dab.radius > 0) || !(std::abs(dab.strength) > 0 && std::abs(dab.strength) <= 1) || !std::isfinite(dab.radius) || !std::isfinite(dab.strength)
        || !std::isfinite(dab.center.x) || !std::isfinite(dab.center.y) || !std::isfinite(dab.center.z))
        return false;
    const double pitch = w.getVoxelSizeX() * 32.0;
    const double extent = dab.radius + (dab.smooth || dab.flatten ? 0.0 : 2.0 * w.getVoxelSizeX());
    auto bounds = [&](double center, double origin, unsigned grid, int& low, int& high) {
        const double a = (center - origin - extent) / pitch;
        const double b = (center - origin + extent) / pitch;
        if (a >= grid || b < 0) return false;
        low = int(std::max(a, 0.0));
        high = int(std::min(b, double(grid - 1)));
        return true;
    };
    Job job{dab};
    if (!bounds(dab.center.x, w.worldMin.x, w.gridX, job.low.x, job.high.x) ||
        !bounds(dab.center.y, w.worldMin.y, w.gridY, job.low.y, job.high.y) ||
        !bounds(dab.center.z, w.worldMin.z, w.gridZ, job.low.z, job.high.z)) return false;
    if (dab.smooth) {
        const auto width = uint64_t(job.high.x-job.low.x+1);
        if (width * (job.high.z-job.low.z+2) + 1 > 4096) {
            ++stats_.backpressure;
            return false;
        }
    }
    job.cursor = job.low;
    jobs_.push_back(job);
    return true;
}

void Authoring::submit() {
    auto key = jobs_.front().cursor;
    auto dab = jobs_.front().dab;
    auto hit = std::find_if(slots_.begin(), slots_.end(), [&](auto& s) {
        return s.touched && s.key == key && s.revision == provider_->revision(key);
    });
    dab.reuseFine = !dab.smooth && hit != slots_.end();
    if (hit == slots_.end())
        hit = std::min_element(slots_.begin(), slots_.end(), [](auto a, auto b){return a.touched < b.touched;});
    slot_ = unsigned(hit - slots_.begin());
    std::vector<Page> batch;
    dependencies_.clear();
    evaluator_.clearStaging();
    const auto generation = provider_->generation();
    for (unsigned l = 0; l < Levels; ++l) {
        Page p{key.x, key.y, key.z, l, l ? FineSlots + l - 1 : (dab.smooth ? Scratch : slot_), 0};
        uint64_t revision = 0;
        if (l == 0 && dab.reuseFine) revision = hit->revision;
        // Legacy VXD replaces the base below the virtual stack. Keep both
        // its bytes and compare-and-swap revision in the VXD domain.
        else if (!evaluator_.stage(p, revision, false, false, false)) return;
        edits_[l] = {key, result_.data() + l * Provider::pageBytes, revision};
        batch.push_back(p);
        key = {l+1, key.x / 2, key.y / 2, key.z / 2};
    }
    SmoothInput stencil;
    if (dab.smooth) {
        const auto& job = jobs_.front();
        const auto& w = evaluator_.config();
        const unsigned width = job.high.x-job.low.x+1;
        const unsigned dx = job.cursor.x-job.low.x, dz = job.cursor.z-job.low.z;
        frontier_.resize(1 + width*(job.high.z-job.low.z+2));
        faceIndices_ = {0, 1+dx, 1+width+dz*width+dx};
        if (dx) stencil.previous[0] = frontier_[faceIndices_[0]].data();
        if (dz) stencil.previous[1] = frontier_[faceIndices_[1]].data();
        if (job.cursor.y > job.low.y) stencil.previous[2] = frontier_[faceIndices_[2]].data();
        stencil.output = slot_;
        for (unsigned f=0; f<6; ++f) {
            auto k = job.cursor;
            (f<2 ? k.x : f<4 ? k.z : k.y) += (f&1) ? 1 : -1;
            stencil.neighbors[f] = UINT32_MAX;
            if (!(f&1) && stencil.previous[f/2]) continue;
            if (unsigned(k.x)>=w.gridX || unsigned(k.y)>=w.gridY || unsigned(k.z)>=w.gridZ) continue;
            Page peer{k.x,k.y,k.z,0,Scratch+1+f,0};
            uint64_t revision;
            if (!evaluator_.stage(peer,revision,false,false,false)) return;
            dependencies_.push_back({k,revision});
            batch.push_back(peer);
            stencil.neighbors[f] = peer.slot;
        }
    }
    if (generation != provider_->generation()) return;
    if (dab.reuseFine) ++stats_.hits;
    else if (hit->touched) ++stats_.evictions;
    *hit = {}; // uncommitted output must never be treated as a hit
    checkAuthoring(allocator_->Reset());
    checkAuthoring(list_->Reset(allocator_.Get(), nullptr));
    evaluator_.record(list_.Get(), batch, 0, pool_.Get(), dab, dab.smooth ? &stencil : nullptr);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {pool_.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE};
    list_->ResourceBarrier(1, &barrier);
    list_->CopyBufferRegion(readback_.Get(), 0, pool_.Get(), slot_*Stride, Stride);
    list_->CopyBufferRegion(readback_.Get(), Stride, pool_.Get(), FineSlots*Stride, (Levels-1)*Stride);
    if (dab.smooth) list_->CopyBufferRegion(readback_.Get(),Levels*Stride,pool_.Get(),Scratch*Stride,Stride);
    checkAuthoring(list_->Close());
    ID3D12CommandList* lists[]{list_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    checkAuthoring(queue_->Signal(fence_.Get(), ++serial_));
    inFlight_ = true;
    stats_.transfers += (Levels + unsigned(dab.smooth)) * Stride;
}

void Authoring::publish() {
    if (!staged_) {
        void* mapped;
        checkAuthoring(readback_->Map(0, nullptr, &mapped));
        const auto* src = static_cast<const uint32_t*>(mapped);
        bool changed = false;
        for (unsigned l = 0; l < Levels; ++l) {
            auto* dst = result_.data() + l * Provider::pageBytes;
            for (int y = 0; y < 32; ++y)
                for (int z = 0; z < 32; ++z)
                    for (int x = 0; x < 32; ++x) {
                        auto v = src[x + 33*z + 1089*y];
                        if (!l && (v & 256u)) changed = true;
                        dst[x + 32*z + 1024*y] = uint8_t(v);
                    }
            if (l) Provider::filterChild(edits_[l-1].key, edits_[l-1].data, dst);
            src += Stride / 4;
        }
        if (jobs_.front().dab.smooth) {
            for (unsigned i=0;i<32;++i) for (unsigned j=0;j<32;++j) {
                nextFaces_[0][i+32*j] = uint8_t(src[31+33*i+1089*j]);
                nextFaces_[1][i+32*j] = uint8_t(src[i+33*31+1089*j]);
                nextFaces_[2][i+32*j] = uint8_t(src[i+33*j+1089*31]);
            }
        }
        const D3D12_RANGE noWrites{};
        readback_->Unmap(0, &noWrites);
        if (!changed) {
            advance();
            return;
        }
        staged_ = true;
    }
    for (const auto& [key,version] : dependencies_) {
        if (provider_->revision(key) == version) continue;
        ++stats_.conflicts;
        staged_ = inFlight_ = false;
        return;
    }
    uint64_t revision;
    if (!provider_->commitBatch(edits_.data(), Levels, &revision)) {
        for (auto& edit : edits_) if (provider_->revision(edit.key) != edit.expectedRevision) {
            ++stats_.conflicts;
            staged_ = inFlight_ = false; // re-evaluate the same dab on the new base
            return;
        }
        ++stats_.backpressure;
        return;
    }
    slots_[slot_] = {edits_[0].key, revision, serial_};
    ++stats_.commits;
    advance();
}

void Authoring::advance() {
    staged_ = inFlight_ = false;
    auto& j = jobs_.front();
    if (j.dab.smooth) for (int i=0;i<3;++i) frontier_[faceIndices_[i]] = nextFaces_[i];
    if (++j.cursor.x <= j.high.x) return;
    j.cursor.x = j.low.x;
    if (++j.cursor.z <= j.high.z) return;
    j.cursor.z = j.low.z;
    if (++j.cursor.y > j.high.y) jobs_.pop_front();
}

void Authoring::update() {
    if (inFlight_) {
        const auto value = fence_->GetCompletedValue();
        if (value == UINT64_MAX) throw std::runtime_error("Authoring device removed");
        if (value < serial_) return;
        if (cancelled_) cancelled_ = inFlight_ = staged_ = false;
        else publish();
    }
    if (!inFlight_ && !jobs_.empty()) submit();
}

void Authoring::cancel() {
    jobs_.clear();
    cancelled_ = inFlight_; // already committed transactions are unaffected
}

bool Authoring::flush() {
    if (!provider_) return true;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!idle()) {
        auto before = stats_.commits;
        update();
        if (before != stats_.commits)
            deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        if (std::chrono::steady_clock::now() >= deadline) return false;
        if (!idle()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return provider_->flush();
}

Authoring::~Authoring() {
    if (inFlight_) fence_->SetEventOnCompletion(serial_, nullptr);
}

AuthoringStats Authoring::stats() const {
    auto result = stats_;
    for (auto& slot : slots_) result.resident += slot.touched != 0;
    result.dirty = inFlight_ ? Levels : 0;
    result.stagingBytes += frontier_.capacity() * sizeof(Face) + sizeof(nextFaces_);
    result.queued = unsigned(jobs_.size());
    return result;
}
}
