#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdint.h>

#include "compute/cuda/voxelCodec.h"

extern "C" __global__ void find_ca_seeds_ccl_fixed_kernel(
    const uint8_t* in_densities,
    uint16_t* out_temp_seeds,
    unsigned int* out_seed_counts,
    unsigned int* out_overflow,
    unsigned int seed_capacity,
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (chunkIdx >= chunkCount) return;

    extern __shared__ uint16_t smem_labels_flat[];

    __shared__ unsigned int smem_seed_count;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    int tx = tid % 16;
    int ty = tid / 16;

    if (tid == 0) smem_seed_count = 0;

    int chunk_base_1d = chunkIdx * 32768;

    uint32_t reg_geometry[4] = {0};

    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t geom = 0;
        int base_idx = chunk_base_1d + cy * 1024 + cx * 32;

        for (int z = 0; z < 32; ++z) {
            int flat_idx = cy * 1024 + cx * 32 + z;
            if (in_densities[base_idx + z] > 0) {
                geom |= (1u << z);

                smem_labels_flat[flat_idx] = (uint16_t)flat_idx;
            } else {
                smem_labels_flat[flat_idx] = 0xFFFF;
            }
        }
        reg_geometry[t] = geom;
    }
    __syncthreads();

    #pragma unroll 4
    for (int iter = 0; iter < 32; ++iter) {
        int my_changed = 0;

        for (int t = 0; t < 4; ++t) {
            uint32_t geom = reg_geometry[t];
            if (!geom) continue;

            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];

            uint32_t g_copy = geom;
            while (g_copy > 0) {
                int z = __ffs(g_copy) - 1;
                g_copy &= ~(1u << z);

                int flat_idx = cy * 1024 + cx * 32 + z;
                uint16_t curr_label = smem_labels_flat[flat_idx];
                uint16_t min_label = curr_label;

                if (z > 0  && (geom & (1u << (z - 1)))) min_label = min(min_label, smem_labels_flat[flat_idx - 1]);
                if (z < 31 && (geom & (1u << (z + 1)))) min_label = min(min_label, smem_labels_flat[flat_idx + 1]);

                if (cx > 0) {
                    uint16_t n_label = smem_labels_flat[flat_idx - 32];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                if (cx < 31) {
                    uint16_t n_label = smem_labels_flat[flat_idx + 32];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }

                if (cy > 0) {
                    uint16_t n_label = smem_labels_flat[flat_idx - 1024];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }
                if (cy < 31) {
                    uint16_t n_label = smem_labels_flat[flat_idx + 1024];
                    if (n_label != 0xFFFF) min_label = min(min_label, n_label);
                }

                if (min_label < curr_label) {
                    smem_labels_flat[flat_idx] = min_label;
                    my_changed = 1;
                }
            }
        }
        __syncthreads();

        if (__syncthreads_count(my_changed) == 0) {
            break;
        }
    }

    unsigned int seed_out_base = chunkIdx * seed_capacity;

    for (int t = 0; t < 4; ++t) {
        uint32_t geom = reg_geometry[t];
        if (!geom) continue;

        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];

        uint32_t g_copy = geom;
        while (g_copy > 0) {
            int z = __ffs(g_copy) - 1;
            g_copy &= ~(1u << z);

            uint16_t my_1d_id = (uint16_t)(z + cx * 32 + cy * 1024);

            if (smem_labels_flat[my_1d_id] == my_1d_id) {
                unsigned int s_idx = atomicAdd(&smem_seed_count, 1);
                if (s_idx < seed_capacity) {
                    out_temp_seeds[seed_out_base + s_idx] = my_1d_id;
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int found = smem_seed_count;
        out_seed_counts[chunkIdx] = (found < seed_capacity) ? found : seed_capacity;
        out_overflow[chunkIdx]    = (found > seed_capacity) ? (found - seed_capacity) : 0u;
    }
}

extern "C" __global__ void compact_seeds_kernel(
    const uint16_t* in_strided_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    uint16_t* out_packed_seeds,
    unsigned int seed_capacity,
    unsigned int chunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    if (chunkIdx >= chunkCount) return;

    unsigned int count = in_seed_counts[chunkIdx];
    unsigned int src_base = chunkIdx * seed_capacity;
    unsigned int dst_base = in_seed_offsets[chunkIdx];

    for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
        out_packed_seeds[dst_base + i] = in_strided_seeds[src_base + i];
    }
}

__device__ __forceinline__ uint32_t z_fill_from(uint32_t valid, int seedBit) {
    const uint32_t s  = 1u << seedBit;
    const uint32_t up = ((valid + s) ^ valid) & valid;
    const uint32_t vr = __brev(valid);
    const uint32_t sr = __brev(s);
    const uint32_t dn = __brev(((vr + sr) ^ vr) & vr);
    return up | dn;
}

__device__ __forceinline__ uint32_t z_run_starts(uint32_t v) { return v & ~(v << 1); }

__device__ __forceinline__ int z_run_slot(uint32_t v, int base) {
    return __popc(z_run_starts(v) & ((1u << base) - 1u));
}

__device__ __forceinline__ unsigned int labels_root(const uint16_t* labels, int cx, int cy, int slot) {
    return labels[((cy * 32 + cx) << 4) + slot];
}

__device__ __forceinline__ uint32_t ptx_and_not_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0x20;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

__device__ __forceinline__ uint32_t eval_4b(uint32_t val, int z_base) {
    uint32_t mask = 0;
    if (val) {
        if (val & 0x000000FF) mask |= (1u << (z_base + 0));
        if (val & 0x0000FF00) mask |= (1u << (z_base + 1));
        if (val & 0x00FF0000) mask |= (1u << (z_base + 2));
        if (val & 0xFF000000) mask |= (1u << (z_base + 3));
    }
    return mask;
}

__device__ int bitplane_ccl_labels(uint32_t (*set)[33], uint16_t* labels, int tid, int maxIters)
{
    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};
    const int tx = tid % 16;
    const int ty = tid / 16;

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t S = set[cy][cx];

        uint32_t starts = z_run_starts(S);
        int slot = 0;
        while (starts) {
            const int b = __ffs(starts) - 1;
            starts &= (starts - 1u);
            labels[((cy * 32 + cx) << 4) + slot] = (uint16_t)(b + cx * 32 + cy * 1024);
            ++slot;
        }
    }
    __syncthreads();

    int converged = 0;
    for (int iter = 0; iter < maxIters; ++iter) {
        int changed = 0;

        for (int t = 0; t < 4; ++t) {
            const int cx = tx + TILE_X[t];
            const int cy = ty + TILE_Y[t];
            const uint32_t S = set[cy][cx];
            if (!S) continue;

            uint32_t starts = z_run_starts(S);
            int slot = 0;
            while (starts) {
                const int b = __ffs(starts) - 1;
                starts &= (starts - 1u);

                const uint32_t run = z_fill_from(S, b);
                const int myIdx = ((cy * 32 + cx) << 4) + slot;
                const uint16_t mine = labels[myIdx];
                uint16_t best = mine;

                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int nx = cx + ((n == 0) ? -1 : (n == 1) ? 1 : 0);
                    const int ny = cy + ((n == 2) ? -1 : (n == 3) ? 1 : 0);
                    if (nx < 0 || nx > 31 || ny < 0 || ny > 31) continue;

                    const uint32_t N = set[ny][nx];
                    uint32_t overlap = N & run;
                    while (overlap) {
                        const int z = __ffs(overlap) - 1;
                        const uint32_t nrun = z_fill_from(N, z);
                        overlap &= ~nrun;

                        const int nslot = z_run_slot(N, __ffs(nrun) - 1);
                        const uint16_t nl = labels[((ny * 32 + nx) << 4) + nslot];
                        if (nl < best) best = nl;
                    }
                }

                if (best < mine) {
                    labels[myIdx] = best;
                    changed = 1;
                }
                ++slot;
            }
        }

        __syncthreads();
        if (__syncthreads_count(changed) == 0) { converged = 1; break; }
    }

    return converged;
}

extern "C" __global__ void classify_and_seed_volumes_kernel(
    const uint8_t* in_densities,
    uint32_t* out_shell_masks,
    uint16_t* out_shell_seeds,
    unsigned int* out_seed_counts,
    unsigned int* out_seed_overflow,
    uint32_t* out_volume_records,
    unsigned int* out_volume_counts,
    unsigned int* out_volume_overflow,
    unsigned int* out_ccl_fallback,
    unsigned int seed_capacity,
    unsigned int volume_capacity,
    unsigned int chunkCount)
{
    const unsigned int chunkIdx = blockIdx.x;
    const int tid = threadIdx.x;
    if (chunkIdx >= chunkCount) return;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};
    const int tx = tid % 16;
    const int ty = tid / 16;

    __shared__ uint32_t smem_geom[32][33];
    __shared__ uint32_t smem_set[32][33];
    __shared__ uint32_t smem_bad[32][33];
    __shared__ uint16_t smem_label[1024 * 16];
    __shared__ unsigned int smem_seed_count;
    __shared__ unsigned int smem_vol_count;

    if (tid == 0) { smem_seed_count = 0; smem_vol_count = 0; }

    const unsigned int density_base = chunkIdx * 32768u;

    uint32_t reg_geom[4];
    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];

        uint32_t g = 0;
        const unsigned int base = density_base + cy * 1024 + cx * 32;
        for (int z = 0; z < 32; ++z) {
            if (in_densities[base + z] > 0) g |= (1u << z);
        }

        reg_geom[t] = g;
        smem_geom[cy][cx] = g;
        smem_bad[cy][cx] = 0;
    }
    __syncthreads();

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t g = reg_geom[t];

        smem_set[cy][cx] = g & (g << 1) & (g >> 1)
                             & ((cx > 0)  ? smem_geom[cy][cx - 1] : 0u)
                             & ((cx < 31) ? smem_geom[cy][cx + 1] : 0u)
                             & ((cy > 0)  ? smem_geom[cy - 1][cx] : 0u)
                             & ((cy < 31) ? smem_geom[cy + 1][cx] : 0u);
    }
    __syncthreads();

    const int converged = bitplane_ccl_labels(smem_set, smem_label, tid, 128);

    if (!converged) {
        for (int t = 0; t < 4; ++t) smem_set[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    __syncthreads();

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t S = smem_set[cy][cx];
        if (!S) continue;

        uint32_t starts = z_run_starts(S);
        int slot = 0;
        while (starts) {
            const int b = __ffs(starts) - 1;
            starts &= (starts - 1u);

            const unsigned int lbl = labels_root(smem_label, cx, cy, slot);
            const uint8_t rootD = in_densities[density_base + lbl];

            uint32_t run = z_fill_from(S, b);
            while (run) {
                const int z = __ffs(run) - 1;
                run &= (run - 1u);
                if (in_densities[density_base + cy * 1024 + cx * 32 + z] != rootD) {
                    atomicOr(&smem_bad[lbl / 1024][(lbl / 32) % 32], 1u << (lbl % 32));
                    break;
                }
            }
            ++slot;
        }
    }
    __syncthreads();

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t S = smem_set[cy][cx];
        if (!S) continue;

        uint32_t starts = z_run_starts(S);
        int slot = 0;
        while (starts) {
            const int b = __ffs(starts) - 1;
            starts &= (starts - 1u);

            const unsigned int myIdx = (unsigned int)(b + cx * 32 + cy * 1024);
            const bool isRoot = (labels_root(smem_label, cx, cy, slot) == myIdx);

            const bool demoted = ((smem_bad[cy][cx] >> b) & 1u) != 0u;

            if (isRoot && !demoted) {
                const unsigned int s = atomicAdd(&smem_vol_count, 1u);
                if (s < volume_capacity) {
                    const uint32_t d = in_densities[density_base + myIdx];

                    out_volume_records[chunkIdx * volume_capacity + s] = (myIdx | 0x8000u) | (d << 16);
                } else {
                    atomicOr(&smem_bad[cy][cx], 1u << b);
                }
            }
            ++slot;
        }
    }
    __syncthreads();

    uint32_t reg_interior[4];
    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t S = smem_set[cy][cx];

        uint32_t keep = S;
        uint32_t starts = z_run_starts(S);
        int slot = 0;
        while (starts) {
            const int b = __ffs(starts) - 1;
            starts &= (starts - 1u);

            const unsigned int lbl = labels_root(smem_label, cx, cy, slot);
            if ((smem_bad[lbl / 1024][(lbl / 32) % 32] >> (lbl % 32)) & 1u) {
                keep &= ~z_fill_from(S, b);
            }
            ++slot;
        }
        reg_interior[t] = keep;
    }
    __syncthreads();

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t shell = reg_geom[t] & ~reg_interior[t];

        smem_set[cy][cx] = shell;
        out_shell_masks[chunkIdx * 1024u + cy * 32 + cx] = shell;
    }
    __syncthreads();

    bitplane_ccl_labels(smem_set, smem_label, tid, 256);

    for (int t = 0; t < 4; ++t) {
        const int cx = tx + TILE_X[t];
        const int cy = ty + TILE_Y[t];
        const uint32_t S = smem_set[cy][cx];
        if (!S) continue;

        uint32_t starts = z_run_starts(S);
        int slot = 0;
        while (starts) {
            const int b = __ffs(starts) - 1;
            starts &= (starts - 1u);

            const unsigned int myIdx = (unsigned int)(b + cx * 32 + cy * 1024);
            if (labels_root(smem_label, cx, cy, slot) == myIdx) {
                const unsigned int s = atomicAdd(&smem_seed_count, 1u);
                if (s < seed_capacity) {
                    out_shell_seeds[chunkIdx * seed_capacity + s] = (uint16_t)myIdx;
                }
            }
            ++slot;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const unsigned int seeds = smem_seed_count;
        const unsigned int vols  = smem_vol_count;

        out_seed_counts[chunkIdx]     = (seeds < seed_capacity) ? seeds : seed_capacity;
        out_seed_overflow[chunkIdx]   = (seeds > seed_capacity) ? (seeds - seed_capacity) : 0u;
        out_volume_counts[chunkIdx]   = (vols < volume_capacity) ? vols : volume_capacity;
        out_volume_overflow[chunkIdx] = (vols > volume_capacity) ? (vols - volume_capacity) : 0u;
        out_ccl_fallback[chunkIdx]    = converged ? 0u : 1u;
    }
}

extern "C" __global__ void mega_cellular_encoder_kernel_256(
    const uint8_t* in_densities,
    const uint16_t* in_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    uint16_t* out_temp_payloads,
    unsigned int* out_payload_counts,
    unsigned int payload_capacity,
    unsigned int* out_overflow,
    unsigned int chunkCount,

    const uint32_t* in_geometry_masks)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (chunkIdx >= chunkCount) return;

    int tx = tid % 16;
    int ty = tid / 16;
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    __shared__ uint32_t smem_geometry[35][35];
    __shared__ uint32_t smem_visited[35][35];
    __shared__ uint32_t smem_wave_in[35][35];

    __shared__ uint32_t smem_warp_sums[32];
    __shared__ uint32_t smem_chunk_head;
    __shared__ uint32_t smem_block_payload_count;

    for (int i = tid; i < 1225; i += 256) {
        ((uint32_t*)smem_geometry)[i] = 0;
        ((uint32_t*)smem_visited)[i] = 0;
        ((uint32_t*)smem_wave_in)[i] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    int my_seed_count = in_seed_counts[chunkIdx];
    int seed_base = in_seed_offsets[chunkIdx];

    unsigned int density_base = chunkIdx * 32768u;
    unsigned int payload_base = chunkIdx * payload_capacity;

    for (int i = tid; i < my_seed_count; i += 256) {
        uint16_t s = in_seeds[seed_base + i];
        int sz = s % 32;
        int sx = (s / 32) % 32 + 2;
        int sy = s / 1024 + 2;
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_visited[sy][sx], (1u << sz));
    }
    __syncthreads();

    uint32_t reg_geometry[4] = {0};
    uint32_t reg_visited[4] = {0};
    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};

    for (int t = 0; t < 4; ++t) {
        int cx = tx + TILE_X[t];
        int cy = ty + TILE_Y[t];
        uint32_t my_geometry = 0;

        if (in_geometry_masks) {
            my_geometry = in_geometry_masks[chunkIdx * 1024u + cy * 32 + cx];
        } else {
            unsigned int base_idx = density_base + cy * 1024 + cx * 32;
            for (int z = 0; z < 32; ++z) {
                if (in_densities[base_idx + z] > 0) {
                    my_geometry |= (1u << z);
                }
            }
        }

        int sx = cx + 2;
        int sy = cy + 2;

        smem_geometry[sy][sx] = my_geometry;
        uint32_t my_w = smem_wave_in[sy][sx] & my_geometry;
        uint32_t my_v = smem_visited[sy][sx] & my_geometry;

        smem_wave_in[sy][sx] = my_w;
        smem_visited[sy][sx] = my_v;

        reg_geometry[t] = my_geometry;
        reg_wave_in[t] = my_w;
        reg_visited[t] = my_v;
    }
    __syncthreads();

    int active_wave = 1;
    constexpr int NUM_WARPS = 256 / 32;

    while (active_wave > 0)
    {
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            my_payload_count += __popc(reg_wave_in[t]);
        }

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        if (warp_id == 0) {
            int warp_base = (lane_id < NUM_WARPS) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;

            #pragma unroll
            for (int offset = 1; offset < NUM_WARPS; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < NUM_WARPS) {
                smem_warp_sums[lane_id] = w_sum - warp_base;
                if (lane_id == NUM_WARPS - 1) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        int read_warp_offset = smem_warp_sums[warp_id];
        unsigned int write_ptr = payload_base + smem_chunk_head + read_warp_offset + my_warp_offset;

        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];

            int sx = cx + 2;
            int sy = cy + 2;

            uint32_t my_v = reg_geometry[t] & ~reg_visited[t];

            uint32_t w_L = smem_wave_in[sy][sx - 1];
            uint32_t w_R = smem_wave_in[sy][sx + 1];
            uint32_t w_U = smem_wave_in[sy - 1][sx];
            uint32_t w_D = smem_wave_in[sy + 1][sx];

            uint32_t z_neighbors = w_L | w_R | w_U | w_D;

            uint32_t m4 = ptx_and_not_and(w, z_neighbors >> 1, my_v >> 1);
            uint32_t m5 = ptx_and_not_and(w, (z_neighbors << 1) | (w << 2), my_v << 1);

            if (m4) reg_z_out[t] |= (m4 << 1);
            if (m5) reg_z_out[t] |= (m5 >> 1);

            if (w > 0) {
                uint32_t v0 = smem_geometry[sy][sx + 1] & ~smem_visited[sy][sx + 1];
                uint32_t v1 = smem_geometry[sy][sx - 1] & ~smem_visited[sy][sx - 1];
                uint32_t v2 = smem_geometry[sy + 1][sx] & ~smem_visited[sy + 1][sx];
                uint32_t v3 = smem_geometry[sy - 1][sx] & ~smem_visited[sy - 1][sx];

                uint32_t m0 = w & v0;
                uint32_t m1 = ptx_and_not_and(w, smem_wave_in[sy][sx - 2], v1);
                uint32_t m2 = ptx_and_not_and(w, smem_wave_in[sy + 1][sx - 1] | smem_wave_in[sy + 1][sx + 1], v2);
                uint32_t m3 = ptx_and_not_and(w, smem_wave_in[sy - 1][sx - 1] | smem_wave_in[sy - 1][sx + 1] | smem_wave_in[sy - 2][sx], v3);

                uint32_t wave_copy = w;
                while (wave_copy > 0) {
                    uint32_t z = __ffs(wave_copy) - 1;
                    wave_copy &= ~(1u << z);

                    uint32_t mask_z = 1u << z;

                    uint32_t child_mask =
                        ( (m0 & mask_z) ? 1 : 0 ) |
                        ( (m1 & mask_z) ? 2 : 0 ) |
                        ( (m2 & mask_z) ? 4 : 0 ) |
                        ( (m3 & mask_z) ? 8 : 0 ) |
                        ( (m4 & mask_z) ? 16 : 0) |
                        ( (m5 & mask_z) ? 32 : 0);

                    if (write_ptr < payload_base + payload_capacity) {
                        uint32_t d = in_densities[density_base + cy * 1024 + cx * 32 + z];

                        uint16_t payload = (uint16_t)(child_mask | (d << 6));
                        out_temp_payloads[write_ptr++] = payload;
                    }
                }
            }

            uint32_t next_w = (z_neighbors & my_v) | reg_z_out[t];

            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;
            reg_visited[t] |= next_w;
        }

        __syncthreads();

        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];

            smem_wave_in[cy + 2][cx + 2] = reg_wave_in[t];
            smem_visited[cy + 2][cx + 2] = reg_visited[t];

            if (reg_wave_in[t] > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }

    if (tid == 0) {
        unsigned int produced = smem_chunk_head;
        out_payload_counts[chunkIdx] = (produced < payload_capacity) ? produced : payload_capacity;
        out_overflow[chunkIdx]       = (produced > payload_capacity) ? (produced - payload_capacity) : 0u;
    }
}

extern "C" __global__ void compute_chunk_sizes_kernel(
    const unsigned int* in_seed_counts,
    const unsigned int* in_payload_counts,
    const unsigned int* in_volume_counts,
    unsigned int* out_chunk_sizes,
    unsigned int chunkCount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < chunkCount) {
        const unsigned int volumes = in_volume_counts ? in_volume_counts[i] : 0u;
        out_chunk_sizes[i] = in_seed_counts[i] + in_payload_counts[i] + 2u * volumes;
    } else if (i == chunkCount) {
        out_chunk_sizes[i] = 0;
    }
}

extern "C" __global__ void pack_bitstream_kernel_optimized(
    uint8_t* out_bitstream,
    const uint16_t* in_seeds,
    const unsigned int* in_seed_counts,
    const unsigned int* in_seed_offsets,
    const uint16_t* in_temp_payloads,
    const unsigned int* in_payload_counts,
    const unsigned int* in_global_offsets,
    unsigned int payload_capacity,
    unsigned int chunkCount,
    const uint32_t* in_volume_records,
    const unsigned int* in_volume_counts,
    unsigned int volume_capacity,
    unsigned int occupancy_lo,
    unsigned int occupancy_hi)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    if (chunkIdx >= chunkCount) return;

    uint32_t s_count = in_seed_counts[chunkIdx];
    uint32_t p_count = in_payload_counts[chunkIdx];
    uint32_t v_count = in_volume_counts ? in_volume_counts[chunkIdx] : 0u;

    uint32_t global_offset = in_global_offsets[chunkIdx];

    size_t headerSize = compute::kVoxelBitstreamHeaderSize;
    size_t tocSize = chunkCount * 20;

    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_bitstream;
        header[0] = chunkCount;

        uint32_t total_elements = in_global_offsets[chunkCount];

        header[1] = (uint32_t)(headerSize + tocSize + (total_elements * sizeof(uint16_t)));

        header[2] = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_CA);
        header[3] = 0;

        header[4] = occupancy_lo;
        header[5] = occupancy_hi;
    }

    const uint32_t volume_offset_bytes = 2u * s_count + 2u * p_count;

    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx;
        toc_ptr[1] = v_count;
        toc_ptr[2] = v_count ? volume_offset_bytes : 0u;

        uint32_t data_words_start = (headerSize + tocSize) / 2;
        toc_ptr[3] = (data_words_start + global_offset) * 2;

        uint16_t* toc_counts = (uint16_t*)(&toc_ptr[4]);
        toc_counts[0] = s_count;
        toc_counts[1] = p_count;
    }

    __syncthreads();

    uint8_t* chunk_base = out_bitstream + headerSize + tocSize + (global_offset * 2);

    uint16_t* final_seeds    = (uint16_t*)chunk_base;
    uint8_t* final_masks    = chunk_base + (s_count * 2);
    uint8_t* final_densities = final_masks + p_count;

    uint32_t s_offset = in_seed_offsets[chunkIdx];
    for (int i = tid; i < s_count; i += blockDim.x) {
        final_seeds[i] = in_seeds[s_offset + i];
    }

    uint32_t p_src_base = chunkIdx * payload_capacity;
    for (uint32_t i = tid; i < p_count; i += blockDim.x) {
        uint16_t temp_payload = in_temp_payloads[p_src_base + i];
        final_masks[i]     = (uint8_t)(temp_payload & 0x3F);
        final_densities[i] = (uint8_t)(temp_payload >> 6);
    }

    if (v_count) {
        uint16_t* final_volumes = (uint16_t*)(chunk_base + volume_offset_bytes);
        uint32_t v_src_base = chunkIdx * volume_capacity;
        for (uint32_t i = tid; i < v_count; i += blockDim.x) {
            uint32_t rec = in_volume_records[v_src_base + i];
            final_volumes[i * 2 + 0] = (uint16_t)(rec & 0xFFFFu);
            final_volumes[i * 2 + 1] = (uint16_t)(rec >> 16);
        }
    }
}

__device__ void volume_flood_phase_b(
    const uint16_t* volumes,
    uint32_t volume_count,
    uint32_t (*wave)[33],
    uint32_t (*final_mask)[33],
    uint8_t* out_chunk,
    uint32_t* next_density,
    int tid)
{
    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};
    const int tx = tid % 16;
    const int ty = tid / 16;

    uint32_t written[4];
    for (int t = 0; t < 4; ++t) written[t] = final_mask[ty + TILE_Y[t]][tx + TILE_X[t]];

    uint32_t lastDensity = 0;
    for (;;) {
        if (tid == 0) *next_density = 0xFFFFFFFFu;
        __syncthreads();

        for (uint32_t i = tid; i < volume_count; i += 256) {
            const uint32_t d = volumes[i * 2 + 1] & 0xFFu;
            if (d > lastDensity) atomicMin(next_density, d);
        }
        __syncthreads();

        const uint32_t passDensity = *next_density;
        if (passDensity == 0xFFFFFFFFu) break;

        for (uint32_t i = tid; i < volume_count; i += 256) {
            const uint32_t w0 = volumes[i * 2 + 0];
            if ((w0 & 0x8000u) == 0u) continue;
            if ((volumes[i * 2 + 1] & 0xFFu) != passDensity) continue;

            const uint32_t s = w0 & 0x7FFFu;
            atomicOr(&wave[s / 1024][(s / 32) % 32], 1u << (s % 32));
        }
        __syncthreads();

        int active = 1;
        while (active) {
            uint32_t added[4];

            for (int t = 0; t < 4; ++t) {
                const int cx = tx + TILE_X[t];
                const int cy = ty + TILE_Y[t];

                uint32_t front = wave[cy][cx];
                if (cx > 0)  front |= wave[cy][cx - 1];
                if (cx < 31) front |= wave[cy][cx + 1];
                if (cy > 0)  front |= wave[cy - 1][cx];
                if (cy < 31) front |= wave[cy + 1][cx];

                const uint32_t valid = ~written[t];
                uint32_t entries = front & valid;
                uint32_t fill = 0;
                while (entries) {
                    const uint32_t run = z_fill_from(valid, __ffs(entries) - 1);
                    fill |= run;
                    entries &= ~run;
                }

                added[t] = fill;
                written[t] |= fill;
            }
            __syncthreads();

            int my_active = 0;
            for (int t = 0; t < 4; ++t) {
                const int cx = tx + TILE_X[t];
                const int cy = ty + TILE_Y[t];

                wave[cy][cx] = added[t];

                uint32_t m = added[t];
                if (m) my_active = 1;

                const int base = cy * 1024 + cx * 32;
                while (m) {
                    const int z = __ffs(m) - 1;
                    m &= (m - 1u);
                    out_chunk[base + z] = (uint8_t)passDensity;
                }
            }

            active = __syncthreads_count(my_active);
        }

        lastDensity = passDensity;
    }

    for (int t = 0; t < 4; ++t) final_mask[ty + TILE_Y[t]][tx + TILE_X[t]] = written[t];
    __syncthreads();
}

// `chunk_mask` is the whole of DECISION 2: the container is a SECTOR, the caller usually
// wants a subset of it, and the CPU used to rewrite the container to delete the rest. That
// rewrite cannot survive a DirectStorage read landing the bytes straight in VRAM -- nothing
// on the host ever touches them. So the skip happens here instead: a cleared bit means the
// chunk is neither decompressed nor written, and no page nobody asked for is polluted.
extern "C" __global__ void mega_cellular_decoder_kernel_256(
    const uint8_t* in_bitstream,
    uint8_t* out_densities,
    unsigned int expectedChunkCount,
    const unsigned int* page_indices,
    unsigned long long chunk_mask)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    int tx = tid % 16;
    int ty = tid / 16;
    int lane_id = tid % 32;
    int warp_id = tid / 32;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    __shared__ uint32_t smem_wave_in[32][33];
    __shared__ uint32_t smem_wave_out[32][33];

    __shared__ uint32_t smem_final_mask[32][33];
    __shared__ uint32_t smem_warp_sums[32];
    __shared__ uint32_t smem_chunk_head;
    __shared__ uint32_t smem_block_payload_count;
    __shared__ uint32_t smem_next_density;

    for (int t = 0; t < 4; ++t) {
        smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_wave_out[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_final_mask[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    if (tid < 32) smem_warp_sums[tid] = 0;
    __syncthreads();

    const uint32_t* header = (const uint32_t*)in_bitstream;
    uint32_t chunkCount = header[0];
    if (chunkIdx >= chunkCount || chunkIdx >= expectedChunkCount) return;

    // A dense linear decode can span more than one 64-chunk sector.
    // Only the sparse/scatter interface uses a sector-local mask.
    const bool linear = !page_indices && chunk_mask == ~0ull;
    if (!linear && (chunkIdx >= compute::kVoxelMaxChunksPerContainer ||
                    ((chunk_mask >> chunkIdx) & 1ull) == 0ull)) return;

    const uint32_t* toc = (const uint32_t*)(in_bitstream + compute::kVoxelBitstreamHeaderSize + chunkIdx * 20);
    uint32_t data_offset_bytes = toc[3];
    uint32_t volume_count  = toc[1];
    uint32_t volume_offset = toc[2];
    uint32_t counts = toc[4];
    uint32_t seed_count = counts & 0xFFFF;
    uint32_t payload_count = counts >> 16;

    if (seed_count == 0 && payload_count == 0 && volume_count == 0) return;

    const uint8_t* chunk_base = in_bitstream + data_offset_bytes;
    const uint16_t* seeds     = (const uint16_t*)chunk_base;
    const uint8_t* masks      = chunk_base + (seed_count * 2);
    const uint8_t* densities  = masks + payload_count;
    const uint16_t* volumes   = (const uint16_t*)(chunk_base + volume_offset);

    for (int i = tid; i < seed_count; i += 256) {
        uint16_t s = seeds[i];
        int sz = s % 32;
        int sx = (s / 32) % 32;
        int sy = s / 1024;
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};
    for (int t = 0; t < 4; ++t) {
        reg_wave_in[t] = smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]];
    }

    int active_wave = 1;

    // page_indices is dense over the bits the mask KEPT, not over the container's TOC:
    // entry i belongs to the i-th surviving chunk. Indexing it by chunkIdx would read past
    // the end of the caller's array the moment a mask skipped anything below it.
    const unsigned int keptRank = linear ? chunkIdx :
        (unsigned int)__popcll(chunk_mask & ((1ull << chunkIdx) - 1ull));
    const unsigned int destPage = page_indices ? page_indices[keptRank] : chunkIdx;
    const size_t chunk_base_1d = (size_t)destPage * 32768;

    while (active_wave > 0)
    {
        int my_payload_count = 0;
        for (int t = 0; t < 4; ++t) {
            my_payload_count += __popc(reg_wave_in[t]);
        }

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        if (warp_id == 0) {
            int warp_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;

            #pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < 8) {
                smem_warp_sums[lane_id] = w_sum - warp_base;
                if (lane_id == 7) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        unsigned int read_warp_offset = smem_warp_sums[warp_id];
        unsigned int read_ptr = smem_chunk_head + read_warp_offset + my_warp_offset;

        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            smem_final_mask[ty + TILE_Y[t]][tx + TILE_X[t]] |= w;

            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];

                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z);

                    if (read_ptr < payload_count) {
                        uint8_t child_mask = masks[read_ptr];
                        uint8_t density    = densities[read_ptr];

                        out_densities[chunk_base_1d + cy * 1024 + cx * 32 + z] = density;

                        if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                        if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                        if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                        if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);

                        if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                        if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                    }
                    read_ptr++;
                }
            }
        }
        __syncthreads();

        int my_active = 0;
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];

            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];

            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;

            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0;

            if (next_w > 0) my_active = 1;
        }

        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();

        active_wave = __syncthreads_count(my_active > 0);
    }

    if (volume_count == 0) return;
    __syncthreads();

    volume_flood_phase_b(volumes, volume_count, smem_wave_in, smem_final_mask,
                         out_densities + chunk_base_1d, &smem_next_density, tid);
}

extern "C" __global__ void transcode_ca_to_staging_uint4_kernel(
    const uint8_t* in_bitstream,
    uint8_t* staging_densities_global,
    uint4* staging_tile_masks,
    uint16_t* staging_tile_offsets,
    uint32_t* out_chunk_density_counts,
    unsigned int expectedChunkCount)
{
    unsigned int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    int tx = tid % 16;
    int ty = tid / 16;

    const int TILE_X[4] = {0, 16,  0, 16};
    const int TILE_Y[4] = {0,  0, 16, 16};

    __shared__ uint32_t smem_wave_in[32][33];
    __shared__ uint32_t smem_wave_out[32][33];
    __shared__ uint32_t smem_final_mask[32][33];
    __shared__ uint32_t smem_warp_sums[8];
    __shared__ uint32_t smem_chunk_head;
    __shared__ uint32_t smem_block_payload_count;
    __shared__ uint32_t smem_next_density;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_wave_out[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
        smem_final_mask[ty + TILE_Y[t]][tx + TILE_X[t]] = 0;
    }
    if (tid < 8) smem_warp_sums[tid] = 0;
    __syncthreads();

    const uint32_t* header = (const uint32_t*)in_bitstream;
    uint32_t chunkCount = header[0];
    if (chunkIdx >= chunkCount || chunkIdx >= expectedChunkCount) return;

    const uint32_t* toc = (const uint32_t*)(in_bitstream + compute::kVoxelBitstreamHeaderSize + chunkIdx * 20);
    uint32_t data_offset_bytes = toc[3];
    uint32_t volume_count  = toc[1];
    uint32_t volume_offset = toc[2];
    uint32_t counts = toc[4];
    uint32_t seed_count = counts & 0xFFFF;
    uint32_t payload_count = counts >> 16;

    if (seed_count == 0 && payload_count == 0 && volume_count == 0) {
        if (tid == 0) out_chunk_density_counts[chunkIdx] = 0;

        staging_tile_masks[chunkIdx * 256 + tid] = make_uint4(0, 0, 0, 0);
        staging_tile_offsets[chunkIdx * 256 + tid] = 0;
        return;
    }

    const uint8_t* chunk_base_ptr = in_bitstream + data_offset_bytes;
    const uint16_t* seeds     = (const uint16_t*)chunk_base_ptr;
    const uint8_t* masks      = chunk_base_ptr + (seed_count * 2);
    const uint8_t* densities  = masks + payload_count;
    const uint16_t* volumes   = (const uint16_t*)(chunk_base_ptr + volume_offset);

    uint8_t* my_staging_densities = staging_densities_global + (chunkIdx * 32768);

    for (int i = tid; i < seed_count; i += 256) {
        uint16_t s = seeds[i];
        int sz = s % 32;
        int sx = (s / 32) % 32;
        int sy = s / 1024;
        atomicOr(&smem_wave_in[sy][sx], (1u << sz));
        atomicOr(&smem_final_mask[sy][sx], (1u << sz));
    }

    if (tid == 0) smem_chunk_head = 0;
    __syncthreads();

    uint32_t reg_wave_in[4] = {0};
    uint32_t reg_z_out[4] = {0};
    #pragma unroll
    for (int t = 0; t < 4; ++t) reg_wave_in[t] = smem_wave_in[ty + TILE_Y[t]][tx + TILE_X[t]];

    int active_wave = 1;

    while (active_wave > 0) {
        int my_payload_count = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) my_payload_count += __popc(reg_wave_in[t]);

        int warp_sum = my_payload_count;
        #pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
            if (lane_id >= offset) warp_sum += n;
        }
        int my_warp_offset = warp_sum - my_payload_count;

        if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
        __syncthreads();

        if (warp_id == 0) {
            int warp_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
            int w_sum = warp_base;
            #pragma unroll
            for (int offset = 1; offset < 8; offset *= 2) {
                int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
                if (lane_id >= offset) w_sum += n;
            }
            if (lane_id < 8) {
                smem_warp_sums[lane_id] = w_sum - warp_base;
                if (lane_id == 7) smem_block_payload_count = w_sum;
            }
        }
        __syncthreads();

        unsigned int read_ptr = smem_chunk_head + smem_warp_sums[warp_id] + my_warp_offset;

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t w = reg_wave_in[t];
            if (w > 0) {
                int cx = tx + TILE_X[t];
                int cy = ty + TILE_Y[t];
                while (w > 0) {
                    uint32_t z = __ffs(w) - 1;
                    w &= ~(1u << z);

                    if (read_ptr < payload_count) {
                        uint8_t child_mask = masks[read_ptr];
                        uint8_t density    = densities[read_ptr];

                        my_staging_densities[cy * 1024 + cx * 32 + z] = density;

                        if ((child_mask & (1 << 0)) && cx < 31) atomicOr(&smem_wave_out[cy][cx + 1], 1u << z);
                        if ((child_mask & (1 << 1)) && cx > 0)  atomicOr(&smem_wave_out[cy][cx - 1], 1u << z);
                        if ((child_mask & (1 << 2)) && cy < 31) atomicOr(&smem_wave_out[cy + 1][cx], 1u << z);
                        if ((child_mask & (1 << 3)) && cy > 0)  atomicOr(&smem_wave_out[cy - 1][cx], 1u << z);
                        if ((child_mask & (1 << 4)) && z < 31)  reg_z_out[t] |= (1u << (z + 1));
                        if ((child_mask & (1 << 5)) && z > 0)   reg_z_out[t] |= (1u << (z - 1));
                    }
                    read_ptr++;
                }
            }
        }
        __syncthreads();

        int my_active = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int cx = tx + TILE_X[t];
            int cy = ty + TILE_Y[t];
            uint32_t next_w = smem_wave_out[cy][cx] | reg_z_out[t];
            reg_z_out[t] = 0;
            reg_wave_in[t] = next_w;
            smem_wave_in[cy][cx] = next_w;
            smem_wave_out[cy][cx] = 0;
            if (next_w > 0) {
                atomicOr(&smem_final_mask[cy][cx], next_w);
                my_active = 1;
            }
        }
        if (tid == 0) smem_chunk_head += smem_block_payload_count;
        __syncthreads();
        active_wave = __syncthreads_count(my_active > 0);
    }

    if (volume_count) {
        volume_flood_phase_b(volumes, volume_count, smem_wave_in, smem_final_mask,
                             my_staging_densities, &smem_next_density, tid);
    }

    int tile_x = tid % 16;
    int tile_y = tid / 16;
    int cx0 = tile_x * 2 + 0;
    int cx1 = tile_x * 2 + 1;
    int cy0 = tile_y * 2 + 0;
    int cy1 = tile_y * 2 + 1;

    uint32_t m0 = smem_final_mask[cy0][cx0];
    uint32_t m1 = smem_final_mask[cy0][cx1];
    uint32_t m2 = smem_final_mask[cy1][cx0];
    uint32_t m3 = smem_final_mask[cy1][cx1];

    int my_tile_popc = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);

    int warp_sum = my_tile_popc;
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        int n = __shfl_up_sync(0xFFFFFFFF, warp_sum, offset);
        if (lane_id >= offset) warp_sum += n;
    }
    int my_warp_base_offset = warp_sum - my_tile_popc;

    if (lane_id == 31) smem_warp_sums[warp_id] = warp_sum;
    __syncthreads();

    if (warp_id == 0) {
        int w_base = (lane_id < 8) ? smem_warp_sums[lane_id] : 0;
        int w_sum = w_base;
        #pragma unroll
        for (int offset = 1; offset < 8; offset *= 2) {
            int n = __shfl_up_sync(0xFFFFFFFF, w_sum, offset);
            if (lane_id >= offset) w_sum += n;
        }
        if (lane_id < 8) smem_warp_sums[lane_id] = w_sum - w_base;
    }
    __syncthreads();

    int my_tile_base_offset = smem_warp_sums[warp_id] + my_warp_base_offset;

    staging_tile_masks[chunkIdx * 256 + tid]   = make_uint4(m0, m1, m2, m3);
    staging_tile_offsets[chunkIdx * 256 + tid] = (uint16_t)my_tile_base_offset;

    if (tid == 255) {
        out_chunk_density_counts[chunkIdx] = my_tile_base_offset + my_tile_popc;
    }
}

extern "C" __global__ void compute_transcoded_chunk_sizes_aligned_kernel(
    const uint32_t* in_density_counts,
    uint32_t* out_chunk_sizes_bytes,
    unsigned int chunkCount)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < chunkCount) {
        uint32_t densities_bytes = in_density_counts[i];

        uint32_t raw_size = 4608 + densities_bytes;
        out_chunk_sizes_bytes[i] = (raw_size + 15) & ~15;
    } else if (i == chunkCount) {
        out_chunk_sizes_bytes[i] = 0;
    }
}

extern "C" __global__ void pack_transcoded_bitstream_uint4_kernel(
    uint8_t* out_compacted_bitstream,
    const uint4* staging_tile_masks,
    const uint16_t* staging_tile_offsets,
    const uint8_t* staging_densities_global,
    const uint32_t* in_density_counts,
    const uint32_t* in_global_offsets_bytes,
    unsigned int chunkCount)
{
    int chunkIdx = blockIdx.x;
    int tid = threadIdx.x;

    uint32_t density_count = in_density_counts[chunkIdx];
    uint32_t my_global_offset = in_global_offsets_bytes[chunkIdx];

    size_t headerSize = compute::kVoxelBitstreamHeaderSize;
    size_t tocSize = chunkCount * 20;
    size_t dataSectionStart = (headerSize + tocSize + 15) & ~15;

    if (chunkIdx == 0 && tid == 0) {
        uint32_t* header = (uint32_t*)out_compacted_bitstream;
        header[0] = chunkCount;
        uint32_t total_data_bytes = in_global_offsets_bytes[chunkCount];
        header[1] = (uint32_t)(dataSectionStart + total_data_bytes);

        header[2] = compute::makeVoxelStreamTag(compute::VOXEL_FORMAT_UINT4_TILE);
        header[3] = 0;

        const uint64_t occupancy = compute::denseVoxelOccupancy(chunkCount);
        header[4] = (uint32_t)(occupancy & 0xFFFFFFFFull);
        header[5] = (uint32_t)(occupancy >> 32);
    }

    if (tid == 0) {
        uint32_t* toc_ptr = (uint32_t*)(out_compacted_bitstream + headerSize + chunkIdx * 20);
        toc_ptr[0] = chunkIdx;
        toc_ptr[1] = 0;
        toc_ptr[2] = 0;

        toc_ptr[3] = dataSectionStart + my_global_offset;
        toc_ptr[4] = density_count;
    }
    __syncthreads();

    uint8_t* my_chunk_dest = out_compacted_bitstream + dataSectionStart + my_global_offset;

    uint4* dest_masks       = (uint4*)my_chunk_dest;
    uint16_t* dest_offsets  = (uint16_t*)(my_chunk_dest + 4096);
    uint8_t* dest_densities = my_chunk_dest + 4608;

    uint4 m = staging_tile_masks[chunkIdx * 256 + tid];
    uint16_t my_tile_offset = staging_tile_offsets[chunkIdx * 256 + tid];

    dest_masks[tid] = m;
    dest_offsets[tid] = my_tile_offset;

    const uint8_t* my_staging_densities = staging_densities_global + (chunkIdx * 32768);

    int tile_x = tid % 16;
    int tile_y = tid / 16;

    int cx0 = tile_x * 2 + 0;
    int cx1 = tile_x * 2 + 1;
    int cy0 = tile_y * 2 + 0;
    int cy1 = tile_y * 2 + 1;

    uint32_t masks_arr[4] = {m.x, m.y, m.z, m.w};
    int cx_arr[4]         = {cx0, cx1, cx0, cx1};
    int cy_arr[4]         = {cy0, cy0, cy1, cy1};

    int write_ptr = my_tile_offset;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint32_t mask_copy = masks_arr[c];
        int staging_base_idx = cy_arr[c] * 1024 + cx_arr[c] * 32;

        while (mask_copy > 0) {
            uint32_t z = __ffs(mask_copy) - 1;
            mask_copy &= ~(1u << z);

            dest_densities[write_ptr++] = my_staging_densities[staging_base_idx + z];
        }
    }
}
