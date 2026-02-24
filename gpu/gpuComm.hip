#include <rccl/rccl.h>
#include <mpi.h>
#include <stdio.h>
// #include "gpu_simulate.h"
// #include "global_var.h"
// #include "gpu_hash_op.h"
#include "cal_utils.h"

ncclComm_t gpu_comm;

__global__ void clear_exchange_ghost_kernel(const int ghost_id);
__global__ void clear_exchange_surface_kernel(const int dim_id, const int sector_id);
__global__ void count_exchange_ghost_kernel(const int ghost_id, unsigned long long *d_count);
__global__ void count_exchange_surface_kernel(const int dim_id, const int sector_id, unsigned long long *d_count);
__global__ void onsend2_get_ghost_device(int ghost_id, ChangeLattice_GPU *d_buffer, unsigned long long *d_count, unsigned long long max_size);
__global__ void onsend2_get_surface_device(int dim_id, unsigned int next_sector_id, ChangeLattice_GPU *d_buffer, unsigned long long *d_count, unsigned long long max_size);
__global__ void OnReceive2_surface_kernel(ChangeLattice_GPU *d_buffer, const int receive_len, const int dimension,
                                         const _type_lattice_count sub_box_lattice_size_0,
                                         const _type_lattice_count sub_box_lattice_size_1,
                                         const _type_lattice_count sub_box_lattice_size_2,
                                         const _type_lattice_count neighbour_local_sub_box_0,
                                         const _type_lattice_count neighbour_local_sub_box_1,
                                         const _type_lattice_count neighbour_local_sub_box_2,
                                         unsigned int id,
                                         commGPU::Region_GPU<int> *Send_Regions);
__global__ void OnReceive2_ghost_kernel(ChangeLattice_GPU *d_buffer, const int receive_len, const int dimension,
                                       const _type_lattice_count sub_box_lattice_size_0,
                                       const _type_lattice_count sub_box_lattice_size_1,
                                       const _type_lattice_count sub_box_lattice_size_2,
                                       const _type_lattice_count neighbour_local_sub_box_0,
                                       const _type_lattice_count neighbour_local_sub_box_1,
                                       const _type_lattice_count neighbour_local_sub_box_2,
                                       unsigned int id,
                                       commGPU::Region_GPU<int> *Send_Regions);

__device__ commGPU::Region_GPU<int> g_send_regions56[56];
__global__ void init_send_regions56_kernel();

namespace gpuComm {
hipStream_t stream();
bool ensureBuffer(void **d_ptr, size_t *capacity_bytes, size_t need_bytes, int device_id, const char *label);
ncclResult_t sendRecvBytes(const void *sendbuf, size_t send_bytes, int peer_send, void *recvbuf, size_t recv_bytes, int peer_recv, hipStream_t s);
ncclResult_t sendRecvU64(const unsigned long long *send_u64, int peer_send, unsigned long long *recv_u64, int peer_recv, hipStream_t s);
ncclResult_t barrier(hipStream_t s);
void initSendRegions(hipStream_t s);
void calcSimSendLen(int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s);
void calcGhostSendLen(int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s);
void packSim(ChangeLattice_GPU *d_buffer, size_t capacity_elems, int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s);
void unpackSim(const ChangeLattice_GPU *d_buffer, int receive_len, int dimension,
              _type_lattice_count sub0, _type_lattice_count sub1, _type_lattice_count sub2,
              _type_lattice_count nei0, _type_lattice_count nei1, _type_lattice_count nei2,
              unsigned int id, hipStream_t s);
void packGhost(ChangeLattice_GPU *d_buffer, size_t capacity_elems, int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s);
void unpackGhost(const ChangeLattice_GPU *d_buffer, int receive_len, int dimension,
                _type_lattice_count sub0, _type_lattice_count sub1, _type_lattice_count sub2,
                _type_lattice_count nei0, _type_lattice_count nei1, _type_lattice_count nei2,
                unsigned int id, hipStream_t s);
}

void init_gpu_comm(int rank, int nranks) {
    ncclUniqueId id;        
    if (rank == 0) {
        ncclGetUniqueId(&id);
    }
    MPI_Bcast((void *)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    ncclCommInitRank(&gpu_comm, nranks, id, rank);
    printf("Rank %d: hipccl communicator initialized\n", rank);
}

void finalize_gpu_comm() {
    ncclCommDestroy(gpu_comm);
}

void clear_exchange_ghost_gpu(){
    int blockSize = 256;
    int gridSize = 128;
    for (int i = 0; i < GHOST_HASH_SIZE; i++) {
        hipLaunchKernelGGL(clear_exchange_ghost_kernel, gridSize, blockSize, 0, 0, i);
    }
    hipDeviceSynchronize();
}

void clear_exchange_surface_gpu(){
    int blockSize = 256;
    int gridSize = 128;
    for (int i = 0; i < SURFACE_HASH_SIZE; i++) {
        hipLaunchKernelGGL(clear_exchange_surface_kernel, gridSize, blockSize, 0, 0, 0, i);
        hipLaunchKernelGGL(clear_exchange_surface_kernel, gridSize, blockSize, 0, 0, 1, i);
        hipLaunchKernelGGL(clear_exchange_surface_kernel, gridSize, blockSize, 0, 0, 2, i);
    }
    hipDeviceSynchronize();
}

__global__ void clear_exchange_ghost_kernel(const int ghost_id) {
    GPUHashSet *set = &g_exchange_ghost_Hash[ghost_id];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < set->capacity; i += stride) {
        set->keys[i] = set->empty_flag;
    }
}

__global__ void clear_exchange_surface_kernel(const int dim_id, const int sector_id) {
    GPUHashSet *set = nullptr;
    if (dim_id == 0) {
        set = &g_exchange_surface_x_Hash[sector_id];
    } else if (dim_id == 1) {
        set = &g_exchange_surface_y_Hash[sector_id];
    } else if (dim_id == 2) {
        set = &g_exchange_surface_z_Hash[sector_id];
    } else {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < set->capacity; i += stride) {
        set->keys[i] = set->empty_flag;
    }
}

__global__ void count_exchange_ghost_kernel(const int ghost_id, unsigned long long *d_count) {
    GPUHashSet *set = &g_exchange_ghost_Hash[ghost_id];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    unsigned long long local = 0;
    for (int i = tid; i < set->capacity; i += stride) {
        long int key = set->keys[i];
        if (key != set->empty_flag && key != set->tombstone_flag) {
            local++;
        }
    }
    if (local) atomicAdd(d_count, local);
}

__global__ void count_exchange_surface_kernel(const int dim_id, const int sector_id, unsigned long long *d_count) {
    GPUHashSet *set = nullptr;
    if (sector_id < 0 || sector_id >= SURFACE_HASH_SIZE) return;
    if (dim_id == 0) set = &g_exchange_surface_x_Hash[sector_id];
    else if (dim_id == 1) set = &g_exchange_surface_y_Hash[sector_id];
    else if (dim_id == 2) set = &g_exchange_surface_z_Hash[sector_id];
    else return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    unsigned long long local = 0;
    for (int i = tid; i < set->capacity; i += stride) {
        long int key = set->keys[i];
        if (key != set->empty_flag && key != set->tombstone_flag) {
            local++;
        }
    }
    if (local) atomicAdd(d_count, local);
}

__global__ void init_send_regions56_kernel() {
    int sect = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sect >= 8) return;

    int g0 = (int)g_meta->sector_lattice_size_GPU[0];
    int g1 = (int)g_meta->sector_lattice_size_GPU[1];
    int g2 = (int)g_meta->sector_lattice_size_GPU[2];
    int xc = (int)g_meta->local_split_coord_GPU[0];
    int yc = (int)g_meta->local_split_coord_GPU[1];
    int zc = (int)g_meta->local_split_coord_GPU[2];
    int xb = (int)g_meta->local_sub_box_lattice_region_GPU.x_low;
    int yb = (int)g_meta->local_sub_box_lattice_region_GPU.y_low;
    int zb = (int)g_meta->local_sub_box_lattice_region_GPU.z_low;
    int xe = (int)g_meta->local_sub_box_lattice_region_GPU.x_high;
    int ye = (int)g_meta->local_sub_box_lattice_region_GPU.y_high;
    int ze = (int)g_meta->local_sub_box_lattice_region_GPU.z_high;

    int base = sect * 7;

    switch (sect) {
    case 0:
        g_send_regions56[base + 0] = {xe - g0, yb, zb, xe, yc + g1, zc + g2};
        g_send_regions56[base + 1] = {xe - g0, yb, ze - g2, xe, yc + g1, ze};
        g_send_regions56[base + 2] = {xe - g0, ye - g1, zb, xe, ye, zc + g2};
        g_send_regions56[base + 3] = {xe - g0, ye - g1, ze - g2, xe, ye, ze};
        g_send_regions56[base + 4] = {xb - g0, ye - g1, zb, xc + g0, ye, zc + g2};
        g_send_regions56[base + 5] = {xb - g0, ye - g1, ze - g2, xc + g0, ye, ze};
        g_send_regions56[base + 6] = {xb - g0, yb - g1, ze - g2, xc + g0, yc + g1, ze};
        break;
    case 1:
        g_send_regions56[base + 0] = {xb, yb, zb, xb + g0, yc + g1, zc + g2};
        g_send_regions56[base + 1] = {xb, yb, ze - g2, xb + g0, yc + g1, ze};
        g_send_regions56[base + 2] = {xb, ye - g1, zb, xb + g0, ye, zc + g2};
        g_send_regions56[base + 3] = {xb, ye - g1, ze - g2, xb + g0, ye, ze};
        g_send_regions56[base + 4] = {xc - g0, ye - g1, zb, xe + g0, ye, zc + g2};
        g_send_regions56[base + 5] = {xc - g0, ye - g1, ze - g2, xe + g0, ye, ze};
        g_send_regions56[base + 6] = {xc - g0, yb - g1, ze - g2, xe + g0, yc + g1, ze};
        break;
    case 2:
        g_send_regions56[base + 0] = {xe - g0, yb, zb, xe, yb + g1, zc + g2};
        g_send_regions56[base + 1] = {xe - g0, yb, ze - g2, xe, yb + g1, ze};
        g_send_regions56[base + 2] = {xe - g0, yc - g1, zb, xe, ye, zc + g2};
        g_send_regions56[base + 3] = {xe - g0, yc - g1, ze - g2, xe, ye, ze};
        g_send_regions56[base + 4] = {xb - g0, yb, zb, xc + g0, yb + g1, zc + g2};
        g_send_regions56[base + 5] = {xb - g0, yb, ze - g2, xc + g0, yb + g1, ze};
        g_send_regions56[base + 6] = {xb - g0, yc - g1, ze - g2, xc + g0, ye + g1, ze};
        break;
    case 3:
        g_send_regions56[base + 0] = {xb, yb, zb, xb + g0, yb + g1, zc + g2};
        g_send_regions56[base + 1] = {xb, yb, ze - g2, xb + g0, yb + g1, ze};
        g_send_regions56[base + 2] = {xb, yc - g1, zb, xb + g0, ye, zc + g2};
        g_send_regions56[base + 3] = {xb, yc - g1, ze - g2, xb + g0, ye, ze};
        g_send_regions56[base + 4] = {xc - g0, yb, zb, xe + g0, yb + g1, zc + g2};
        g_send_regions56[base + 5] = {xc - g0, yb, ze - g2, xe + g0, yb + g1, ze};
        g_send_regions56[base + 6] = {xc - g0, yc - g1, ze - g2, xe + g0, ye + g1, ze};
        break;
    case 4:
        g_send_regions56[base + 0] = {xe - g0, yb, zb, xe, yc + g1, zb + g2};
        g_send_regions56[base + 1] = {xe - g0, yb, zc - g2, xe, yc + g1, ze};
        g_send_regions56[base + 2] = {xe - g0, ye - g1, zb, xe, ye, zb + g2};
        g_send_regions56[base + 3] = {xe - g0, ye - g1, zc - g2, xe, ye, ze};
        g_send_regions56[base + 4] = {xb - g0, ye - g1, zb, xc + g0, ye, zb + g2};
        g_send_regions56[base + 5] = {xb - g0, ye - g1, zc - g2, xc + g0, ye, ze};
        g_send_regions56[base + 6] = {xb - g0, yb - g1, zb, xc + g0, yc + g1, zb + g2};
        break;
    case 5:
        g_send_regions56[base + 0] = {xb, yb, zb, xb + g0, yc + g1, zb + g2};
        g_send_regions56[base + 1] = {xb, yb, zc - g2, xb + g0, yc + g1, ze};
        g_send_regions56[base + 2] = {xb, ye - g1, zb, xb + g0, ye, zb + g2};
        g_send_regions56[base + 3] = {xb, ye - g1, zc - g2, xb + g0, ye, ze};
        g_send_regions56[base + 4] = {xc - g0, ye - g1, zb, xe + g0, ye, zb + g2};
        g_send_regions56[base + 5] = {xc - g0, ye - g1, zc - g2, xe + g0, ye, ze};
        g_send_regions56[base + 6] = {xc - g0, yb - g1, zb, xe + g0, yc + g1, zb + g2};
        break;
    case 6:
        g_send_regions56[base + 0] = {xe - g0, yb, zb, xe, yb + g1, zb + g2};
        g_send_regions56[base + 1] = {xe - g0, yb, zc - g2, xe, yb + g1, ze};
        g_send_regions56[base + 2] = {xe - g0, yc - g1, zb, xe, ye, zb + g2};
        g_send_regions56[base + 3] = {xe - g0, yc - g1, zc - g2, xe, ye, ze};
        g_send_regions56[base + 4] = {xb - g0, yb, zb, xc + g0, yb + g1, zb + g2};
        g_send_regions56[base + 5] = {xb - g0, yb, zc - g2, xc + g0, yb + g1, ze};
        g_send_regions56[base + 6] = {xb - g0, yc - g1, zb, xc + g0, ye + g1, zb + g2};
        break;
    case 7:
        g_send_regions56[base + 0] = {xb, yb, zb, xb + g0, yb + g1, zb + g2};
        g_send_regions56[base + 1] = {xb, yb, zc - g2, xb + g0, yb + g1, ze};
        g_send_regions56[base + 2] = {xb, yc - g1, zb, xb + g0, ye, zb + g2};
        g_send_regions56[base + 3] = {xb, yc - g1, zc - g2, xb + g0, ye, ze};
        g_send_regions56[base + 4] = {xc - g0, yb, zb, xe + g0, yb + g1, zb + g2};
        g_send_regions56[base + 5] = {xc - g0, yb, zc - g2, xe + g0, yb + g1, ze};
        g_send_regions56[base + 6] = {xc - g0, yc - g1, zb, xe + g0, ye + g1, zb + g2};
        break;
    default:
        break;
    }
}

namespace gpuComm {
static hipStream_t g_stream = nullptr;
static int *g_barrier_in = nullptr;
static int *g_barrier_out = nullptr;
static unsigned long long *g_sim_counts = nullptr;
static unsigned long long *g_ghost_counts = nullptr;

hipStream_t stream() {
    if (g_stream == nullptr) {
        hipStreamCreate(&g_stream);
    }
    return g_stream;
}

bool ensureBuffer(void **d_ptr, size_t *capacity_bytes, size_t need_bytes, int device_id, const char *label) {
    (void)label;
    hipSetDevice(device_id);
    if (need_bytes == 0) return true;
    if (*d_ptr != nullptr && *capacity_bytes >= need_bytes) return true;
    if (*d_ptr != nullptr) {
        hipFree(*d_ptr);
        *d_ptr = nullptr;
        *capacity_bytes = 0;
    }
    hipError_t e = hipMalloc(d_ptr, need_bytes);
    if (e != hipSuccess) return false;
    *capacity_bytes = need_bytes;
    return true;
}

ncclResult_t sendRecvBytes(const void *sendbuf, size_t send_bytes, int peer_send, void *recvbuf, size_t recv_bytes, int peer_recv, hipStream_t s) {
    ncclGroupStart();
    ncclResult_t r1 = ncclSend(sendbuf, send_bytes, ncclInt8, peer_send, gpu_comm, s);
    ncclResult_t r2 = ncclRecv(recvbuf, recv_bytes, ncclInt8, peer_recv, gpu_comm, s);
    ncclGroupEnd();
    if (r1 != ncclSuccess) return r1;
    if (r2 != ncclSuccess) return r2;
    return ncclSuccess;
}

ncclResult_t sendRecvU64(const unsigned long long *send_u64, int peer_send, unsigned long long *recv_u64, int peer_recv, hipStream_t s) {
    ncclGroupStart();
    ncclResult_t r1 = ncclSend(send_u64, 1, ncclUint64, peer_send, gpu_comm, s);
    ncclResult_t r2 = ncclRecv(recv_u64, 1, ncclUint64, peer_recv, gpu_comm, s);
    ncclGroupEnd();
    if (r1 != ncclSuccess) return r1;
    if (r2 != ncclSuccess) return r2;
    return ncclSuccess;
}

ncclResult_t barrier(hipStream_t s) {
    if (g_barrier_in == nullptr) {
        hipMalloc(&g_barrier_in, sizeof(int));
        hipMalloc(&g_barrier_out, sizeof(int));
        hipMemsetAsync(g_barrier_in, 0, sizeof(int), s);
        hipMemsetAsync(g_barrier_out, 0, sizeof(int), s);
    }
    return ncclAllReduce(g_barrier_in, g_barrier_out, 1, ncclInt32, ncclSum, gpu_comm, s);
}

void initSendRegions(hipStream_t s) {
    hipLaunchKernelGGL(init_send_regions56_kernel, dim3(1), dim3(8), 0, s);
}

__global__ void calc_sim_len_kernel(const int dim_id, unsigned long long *counts, unsigned long long *d_len_out) {
    unsigned long long total = 0;
    if (dim_id == 0) total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
    else if (dim_id == 1) total = counts[0] + counts[1];
    else if (dim_id == 2) total = counts[0];
    d_len_out[0] = total + 1ULL;
}
__global__ void calc_ghost_len_kernel(unsigned long long *counts, unsigned long long *d_len_out) {
    d_len_out[0] = counts[0];
}

void calcSimSendLen(int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s) {
    if (g_sim_counts == nullptr) {
        hipMalloc(&g_sim_counts, 5 * sizeof(unsigned long long));
    }
    hipMemsetAsync(g_sim_counts, 0, 5 * sizeof(unsigned long long), s);
    int blockSize = 256;
    int gridSize = 128;
    if (dim_id == 0) {
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 6, &g_sim_counts[0]);
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 5, &g_sim_counts[1]);
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 3, &g_sim_counts[2]);
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 2, &g_sim_counts[3]);
        hipLaunchKernelGGL(count_exchange_surface_kernel, dim3(gridSize), dim3(blockSize), 0, s, 0, (int)next_sector_id, &g_sim_counts[4]);
    } else if (dim_id == 1) {
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 4, &g_sim_counts[0]);
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 1, &g_sim_counts[1]);
    } else if (dim_id == 2) {
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s, 0, &g_sim_counts[0]);
    } else {
        hipMemsetAsync(d_len_out, 0, sizeof(unsigned long long), s);
        return;
    }
    hipLaunchKernelGGL(calc_sim_len_kernel, dim3(1), dim3(1), 0, s, dim_id, g_sim_counts, d_len_out);
}

void calcGhostSendLen(int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s) {
    if (g_ghost_counts == nullptr) {
        hipMalloc(&g_ghost_counts, sizeof(unsigned long long));
    }
    hipMemsetAsync(g_ghost_counts, 0, sizeof(unsigned long long), s);
    int blockSize = 256;
    int gridSize = 128;
    hipLaunchKernelGGL(count_exchange_surface_kernel, dim3(gridSize), dim3(blockSize), 0, s, dim_id, (int)next_sector_id, g_ghost_counts);
    hipLaunchKernelGGL(calc_ghost_len_kernel, dim3(1), dim3(1), 0, s, g_ghost_counts, d_len_out);
}

__global__ void append_sim_tail_kernel(ChangeLattice_GPU *d_buffer, unsigned long long *d_count, const int dim_id, unsigned long long *counts) {
    unsigned long long pos = atomicAdd(d_count, 1ULL);
    long int cx = 0;
    long int cy = 0;
    long int cz = 0;
    if (dim_id == 0) {
        cx = (long int)counts[0];
        cy = (long int)counts[1];
        cz = (long int)counts[2];
    } else if (dim_id == 1) {
        cx = (long int)counts[0];
        cy = (long int)counts[1];
        cz = 0;
    } else if (dim_id == 2) {
        cx = (long int)counts[0];
        cy = 0;
        cz = 0;
    }
    d_buffer[pos].x = cx;
    d_buffer[pos].y = cy;
    d_buffer[pos].z = cz;
    d_buffer[pos].type = 0;
}

void packSim(ChangeLattice_GPU *d_buffer, size_t capacity_elems, int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s) {
    hipMemsetAsync(d_len_out, 0, sizeof(unsigned long long), s);
    unsigned long long max_size = capacity_elems > 0 ? (unsigned long long)(capacity_elems - 1) : 0ULL;
    int blockSize = 256;
    int gridSize = 128;
    if (dim_id == 0) {
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 6, d_buffer, d_len_out, max_size);
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 5, d_buffer, d_len_out, max_size);
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 3, d_buffer, d_len_out, max_size);
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 2, d_buffer, d_len_out, max_size);
        hipLaunchKernelGGL(onsend2_get_surface_device, dim3(gridSize), dim3(blockSize), 0, s, dim_id, next_sector_id, d_buffer, d_len_out, max_size);
    } else if (dim_id == 1) {
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 4, d_buffer, d_len_out, max_size);
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 1, d_buffer, d_len_out, max_size);
    } else if (dim_id == 2) {
        hipLaunchKernelGGL(onsend2_get_ghost_device, dim3(gridSize), dim3(blockSize), 0, s, 0, d_buffer, d_len_out, max_size);
    }
    if (g_sim_counts != nullptr) {
        hipLaunchKernelGGL(append_sim_tail_kernel, dim3(1), dim3(1), 0, s, d_buffer, d_len_out, dim_id, g_sim_counts);
    }
}

void unpackSim(const ChangeLattice_GPU *d_buffer, int receive_len, int dimension,
              _type_lattice_count sub0, _type_lattice_count sub1, _type_lattice_count sub2,
              _type_lattice_count nei0, _type_lattice_count nei1, _type_lattice_count nei2,
              unsigned int id, hipStream_t s) {
    int blockSize = 256;
    int gridSize = (receive_len + blockSize - 1) / blockSize;
    if (gridSize == 0) gridSize = 1;
    hipLaunchKernelGGL(OnReceive2_surface_kernel, dim3(gridSize), dim3(blockSize), 0, s,
        (ChangeLattice_GPU *)d_buffer,
        receive_len,
        dimension,
        sub0, sub1, sub2,
        nei0, nei1, nei2,
        id,
        (commGPU::Region_GPU<int> *)nullptr
    );
}

void packGhost(ChangeLattice_GPU *d_buffer, size_t capacity_elems, int dim_id, unsigned int next_sector_id, unsigned long long *d_len_out, hipStream_t s) {
    hipMemsetAsync(d_len_out, 0, sizeof(unsigned long long), s);
    unsigned long long max_size = (unsigned long long)capacity_elems;
    int blockSize = 256;
    int gridSize = 128;
    hipLaunchKernelGGL(onsend2_get_surface_device, dim3(gridSize), dim3(blockSize), 0, s, dim_id, next_sector_id, d_buffer, d_len_out, max_size);
}

void unpackGhost(const ChangeLattice_GPU *d_buffer, int receive_len, int dimension,
                _type_lattice_count sub0, _type_lattice_count sub1, _type_lattice_count sub2,
                _type_lattice_count nei0, _type_lattice_count nei1, _type_lattice_count nei2,
                unsigned int id, hipStream_t s) {
    int blockSize = 256;
    int gridSize = (receive_len + blockSize - 1) / blockSize;
    if (gridSize == 0) gridSize = 1;
    hipLaunchKernelGGL(OnReceive2_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, s,
        (ChangeLattice_GPU *)d_buffer,
        receive_len,
        dimension,
        sub0, sub1, sub2,
        nei0, nei1, nei2,
        id,
        (commGPU::Region_GPU<int> *)nullptr
    );
}
}

__global__ void pack_exchange_data_kernel(
    GPUHashSet* hash_set,
    ChangeLattice_GPU* send_buffer,
    int max_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_size) return;
    
    // Iterate through the hash set (simplified for illustration, actual implementation depends on GPUHashSet structure)
    // Assuming GPUHashSet has a way to retrieve keys/values linearly or we iterate through capacity
    // For now, using a placeholder logic as GPUHashSet internal structure access is needed
    // In a real scenario, we might need an index map or atomic counter to pack dense data
}

void syncSimRegions_gpu(int sector_id,int next_sector_id){

}
void addexchange_surface_gpu(int sector_id,int next_sector_id){
   
}

__global__ void onsend2_get_ghost_device(int ghost_id, ChangeLattice_GPU *d_buffer, unsigned long long *d_count, unsigned long long max_size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  GPUHashSet *set = &g_exchange_ghost_Hash[ghost_id];

  // 使用网格跨步循环 (Grid-stride loop) 处理超过线程总数的情况
  for (int i = tid; i < set->capacity; i += stride) {
    long int latticeId = set->keys[i];

    // 排除空槽和墓碑标记
    if (latticeId != set->empty_flag && latticeId != set->tombstone_flag) {
      // 原子操作获取唯一的写入位置
      unsigned long long pos = atomicAdd(d_count, 1ULL);
      if (pos >= max_size) {
        continue;
      }

      // 计算 3D 坐标并填充 buffer
      d_buffer[pos].x = latticeId % g_meta->size_x;
      d_buffer[pos].y = (latticeId / g_meta->size_x) % g_meta->size_y;
      d_buffer[pos].z = latticeId / (g_meta->size_x * g_meta->size_y);
      d_buffer[pos].type = getType(latticeId);
    }
  }
}

__global__ void onsend2_get_surface_device(int dim_id,unsigned int next_sector_id, ChangeLattice_GPU *d_buffer, unsigned long long *d_count, unsigned long long max_size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  GPUHashSet *set = nullptr;
  // GPUHashSet *set = &g_exchange_ghost_Hash[dim_id];
  if (next_sector_id >= SURFACE_HASH_SIZE) {
    return;
  }
  if(dim_id == 0)
    set = &g_exchange_surface_x_Hash[next_sector_id];
  else if (dim_id == 1)
    set = &g_exchange_surface_y_Hash[next_sector_id];
  else if (dim_id == 2)
    set = &g_exchange_surface_z_Hash[next_sector_id];
  if (set == nullptr) return;

  // 使用网格跨步循环 (Grid-stride loop) 处理超过线程总数的情况
  for (int i = tid; i < set->capacity; i += stride) {
    long int latticeId = set->keys[i];

    // 排除空槽和墓碑标记
    if (latticeId != set->empty_flag && latticeId != set->tombstone_flag) {
      // 原子操作获取唯一的写入位置
      unsigned long long pos = atomicAdd(d_count, 1ULL);
      if (pos >= max_size) {
        continue;
      }

      // 计算 3D 坐标并填充 buffer
      d_buffer[pos].x = latticeId % g_meta->size_x;
      d_buffer[pos].y = (latticeId / g_meta->size_x) % g_meta->size_y;
      d_buffer[pos].z = latticeId / (g_meta->size_x * g_meta->size_y);
      d_buffer[pos].type = getType(latticeId);
    }
  }
}
/**
 * @brief 统计 GPUHashSet 中有效元素的数量 (非 empty 且非 tombstone)
 * 
 * @param set_ptr 指向设备端 GPUHashSet 的指针
 * @param d_count 设备端计数器指针 (调用前需清零)
 */
__global__ void count_hash_set_elements_kernel(GPUHashSet *set_ptr, unsigned long long *d_count) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    unsigned long long local_count = 0;
    for (int i = tid; i < set_ptr->capacity; i += stride) {
        long int key = set_ptr->keys[i];
        if (key != set_ptr->empty_flag && key != set_ptr->tombstone_flag) {
            local_count++;
        }
    }

    // 使用原子操作将每个线程的局部计数累加到全局
    if (local_count > 0) {
        atomicAdd(d_count, local_count);
    }
}

__global__ void set_count_kernel(ChangeLattice_GPU *d_buffer, unsigned long long *d_count, long int count_x, long int count_y, long int count_z) {
    // 只有一个线程执行此写入操作
    unsigned long long pos = atomicAdd(d_count, 1ULL);
    d_buffer[pos].x = count_x;
    d_buffer[pos].y = count_y;
    d_buffer[pos].z = count_z;
    d_buffer[pos].type = 0; // 这里的 type 可以设为 0 或约定的标记值，表示这是元数据
}

void onsend2_surface_gpu(ChangeLattice *buffer, int dim_id, unsigned int next_sector_id, int *send_len) {
    int blockSize = 256;
    int gridSize = 128;

    unsigned long long *d_tmp_count;
    hipMalloc(&d_tmp_count, sizeof(unsigned long long));

    unsigned long long count_x = 0;
    unsigned long long count_y = 0;
    unsigned long long count_z = 0;
    unsigned long long payload_total = 0;

    auto count_ghost = [&](int ghost_id) -> unsigned long long {
        hipMemset(d_tmp_count, 0, sizeof(unsigned long long));
        hipLaunchKernelGGL(count_exchange_ghost_kernel, dim3(gridSize), dim3(blockSize), 0, 0, ghost_id, d_tmp_count);
        unsigned long long c = 0;
        hipMemcpy(&c, d_tmp_count, sizeof(unsigned long long), hipMemcpyDeviceToHost);
        return c;
    };
    auto count_surface = [&](int dim, int sector_id) -> unsigned long long {
        hipMemset(d_tmp_count, 0, sizeof(unsigned long long));
        hipLaunchKernelGGL(count_exchange_surface_kernel, dim3(gridSize), dim3(blockSize), 0, 0, dim, sector_id, d_tmp_count);
        unsigned long long c = 0;
        hipMemcpy(&c, d_tmp_count, sizeof(unsigned long long), hipMemcpyDeviceToHost);
        return c;
    };

    if (dim_id == 0) {
        if (next_sector_id >= SURFACE_HASH_SIZE) {
            if (send_len) *send_len = 0;
            hipFree(d_tmp_count);
            return;
        }
        count_x = count_ghost(6);
        count_y = count_ghost(5);
        count_z = count_ghost(3);
        payload_total += count_x;
        payload_total += count_y;
        payload_total += count_z;
        payload_total += count_ghost(2);
        payload_total += count_surface(0, (int)next_sector_id);
    } else if (dim_id == 1) {
        count_x = count_ghost(4);
        count_y = count_ghost(1);
        count_z = 0;
        payload_total += count_x;
        payload_total += count_y;
    } else if (dim_id == 2) {
        count_x = count_ghost(0);
        count_y = 0;
        count_z = 0;
        payload_total += count_x;
    } else {
        if (send_len) *send_len = 0;
        hipFree(d_tmp_count);
        return;
    }

    ChangeLattice_GPU *d_buffer;
    unsigned long long *d_count;
    hipMalloc(&d_buffer, (payload_total + 1ULL) * sizeof(ChangeLattice_GPU));
    hipMalloc(&d_count, sizeof(unsigned long long));
    hipMemset(d_count, 0, sizeof(unsigned long long));

    if (dim_id == 0) {
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 6, d_buffer, d_count, payload_total);
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 5, d_buffer, d_count, payload_total);
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 3, d_buffer, d_count, payload_total);
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 2, d_buffer, d_count, payload_total);
        hipLaunchKernelGGL(onsend2_get_surface_device, gridSize, blockSize, 0, 0, dim_id, next_sector_id, d_buffer, d_count, payload_total);
    } else if (dim_id == 1) {
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 4, d_buffer, d_count, payload_total);
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 1, d_buffer, d_count, payload_total);
    } else {
        hipLaunchKernelGGL(onsend2_get_ghost_device, gridSize, blockSize, 0, 0, 0, d_buffer, d_count, payload_total);
    }

    hipLaunchKernelGGL(set_count_kernel, 1, 1, 0, 0, d_buffer, d_count, (long int)count_x, (long int)count_y, (long int)count_z);
    hipDeviceSynchronize();

    unsigned long long total_len = 0;
    hipMemcpy(&total_len, d_count, sizeof(unsigned long long), hipMemcpyDeviceToHost);
    if (total_len > payload_total + 1ULL) total_len = payload_total + 1ULL;
    if (send_len) *send_len = (int)total_len;

    if (buffer && total_len > 0) {
        ChangeLattice_GPU *h_buffer_gpu;
        hipHostMalloc((void**)&h_buffer_gpu, total_len * sizeof(ChangeLattice_GPU));
        hipMemcpy(h_buffer_gpu, d_buffer, total_len * sizeof(ChangeLattice_GPU), hipMemcpyDeviceToHost);
        for (unsigned long long i = 0; i < total_len; i++) {
            buffer[i].x = h_buffer_gpu[i].x;
            buffer[i].y = h_buffer_gpu[i].y;
            buffer[i].z = h_buffer_gpu[i].z;
            // buffer[i].type._type = h_buffer_gpu[i].type;
            buffer[i].type._type = static_cast<LatticeTypes::lat_type>(h_buffer_gpu[i].type);
        }
        hipHostFree(h_buffer_gpu);
    }

    hipFree(d_buffer);
    hipFree(d_count);
    hipFree(d_tmp_count);
}
__global__ void OnReceive2_surface_kernel(
    ChangeLattice_GPU *d_buffer,
    const int receive_len,
    const int dimension,
    const _type_lattice_count sub_box_lattice_size_0,
    const _type_lattice_count sub_box_lattice_size_1,
    const _type_lattice_count sub_box_lattice_size_2,
    const _type_lattice_count neighbour_local_sub_box_0,
    const _type_lattice_count neighbour_local_sub_box_1,
    const _type_lattice_count neighbour_local_sub_box_2,
    unsigned int id,
    commGPU::Region_GPU<int> *Send_Regions
){
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= receive_len - 1) return;

    long int BCC_DBX = 2;

    if (dimension == 0) {
        if (id % 2 == 1) {
            d_buffer[index].x += BCC_DBX * sub_box_lattice_size_0;
        } else {
            d_buffer[index].x -= BCC_DBX * (sub_box_lattice_size_0 + (neighbour_local_sub_box_0 - sub_box_lattice_size_0));
        }
    } else if (dimension == 1) {
        if (id == 2 || id == 3 || id == 6 || id == 7) {
            d_buffer[index].y += sub_box_lattice_size_1;
        } else {
            d_buffer[index].y -= sub_box_lattice_size_1 + (neighbour_local_sub_box_1 - sub_box_lattice_size_1);
        }
    } else if (dimension == 2) {
        if (id > 3) {
            d_buffer[index].z += sub_box_lattice_size_2;
        } else {
            d_buffer[index].z -= sub_box_lattice_size_2 + (neighbour_local_sub_box_2 - sub_box_lattice_size_2);
        }
    }

    long int x = d_buffer[index].x;
    long int y = d_buffer[index].y;
    long int z = d_buffer[index].z;
    long int latti_id = getId(x, y, z);

    if (hash_set_contains(g_V_Hash, latti_id)) hash_set_remove_atom_op(g_V_Hash, latti_id);
    else if (hash_set_contains(g_Re_Hash, latti_id)) hash_set_remove_atom_op(g_Re_Hash, latti_id);
    else if (hash_set_contains(g_MoMo_Hash, latti_id)) hash_set_remove_atom_op(g_MoMo_Hash, latti_id);
    else if (hash_set_contains(g_MoRe_Hash, latti_id)) hash_set_remove_atom_op(g_MoRe_Hash, latti_id);

    switch (d_buffer[index].type) {
        case LatticeTypes::V: hash_set_insert_atom_op(g_V_Hash, latti_id); break;
        case LatticeTypes::Re: hash_set_insert_atom_op(g_Re_Hash, latti_id); break;
        case LatticeTypes::MoMo: hash_set_insert_atom_op(g_MoMo_Hash, latti_id); break;
        case LatticeTypes::MoRe: hash_set_insert_atom_op(g_MoRe_Hash, latti_id); break;
    }

    for (int sect = 0; sect < 8; sect++) {
        int base = sect * 7;
        for (int i = 0; i < 4; i++) {
            commGPU::Region_GPU<int> r = g_send_regions56[base + i];
            long int x_low = BCC_DBX * r.x_low;
            long int x_high = BCC_DBX * r.x_high;
            if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
                if (!hash_set_contains(&g_exchange_surface_x_Hash[sect], latti_id))
                    hash_set_insert_atom_op(&g_exchange_surface_x_Hash[sect], latti_id);
            }
        }
        for (int i = 0; i < 2; i++) {
            commGPU::Region_GPU<int> r = g_send_regions56[base + 4 + i];
            long int x_low = BCC_DBX * r.x_low;
            long int x_high = BCC_DBX * r.x_high;
            if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
                if (!hash_set_contains(&g_exchange_surface_y_Hash[sect], latti_id))
                    hash_set_insert_atom_op(&g_exchange_surface_y_Hash[sect], latti_id);
            }
        }
        commGPU::Region_GPU<int> r = g_send_regions56[base + 6];
        long int x_low = BCC_DBX * r.x_low;
        long int x_high = BCC_DBX * r.x_high;
        if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
            if (!hash_set_contains(&g_exchange_surface_z_Hash[sect], latti_id))
                hash_set_insert_atom_op(&g_exchange_surface_z_Hash[sect], latti_id);
        }
    }

    ChangeLattice_GPU count_info = d_buffer[receive_len - 1];
    int count = count_info.x;
    
    if (dimension == 0) {
        int last_count = receive_len - 1 - count_info.x - count_info.y - count_info.z;
        if (index >= count && index < count + count_info.y) {
             if (!hash_set_contains(&g_exchange_ghost_Hash[4], latti_id))
                hash_set_insert_atom_op(&g_exchange_ghost_Hash[4], latti_id);
        }
        count += count_info.y;
        
        if (index >= count && index < count + count_info.z) {
             if (!hash_set_contains(&g_exchange_ghost_Hash[1], latti_id))
                hash_set_insert_atom_op(&g_exchange_ghost_Hash[1], latti_id);
        }
        count += count_info.z;

        if (index >= count && index < count + last_count) {
             if (!hash_set_contains(&g_exchange_ghost_Hash[0], latti_id))
                hash_set_insert_atom_op(&g_exchange_ghost_Hash[0], latti_id);
        }
    } else if (dimension == 1) {
        if (index >= count && index < count + count_info.y) {
             if (!hash_set_contains(&g_exchange_ghost_Hash[0], latti_id))
                hash_set_insert_atom_op(&g_exchange_ghost_Hash[0], latti_id);
        }
    }
}

void onReceive2_surface_gpu(
    ChangeLattice *buffer,
    const int receive_len,
    const int dimension,
    const _type_lattice_count *sub_box_lattice_size, 
    const _type_lattice_count *neighbour_local_sub_box, 
    unsigned int id,
    const comm::ColoredDomain *p_domain
){
    commGPU::Region_GPU<int> Send_Regions[24];
    std::array<std::vector<comm::Region<comm::_type_lattice_coord>>, comm::DIMENSION_SIZE> send_regions; // send regions in each dimension
    const int dims[comm::DIMENSION_SIZE] = {comm::DIM_X, comm::DIM_Y, comm::DIM_Z};

    for (int sect = 0; sect < 8; sect++) {
        for (int d = 0; d < commGPU::DIMENSION_SIZE; d++) {
            send_regions[d] = comm::fwCommSectorSendRegion(sect, dims[d], p_domain->lattice_size_ghost,
                                p_domain->local_split_coord, p_domain->local_sub_box_lattice_region);
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].x_low = send_regions[d][0].x_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].y_low = send_regions[d][0].y_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].z_low = send_regions[d][0].z_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].x_high = send_regions[d][0].x_high;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].y_high = send_regions[d][0].y_high;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].z_high = send_regions[d][0].z_high;
        }
    }

    commGPU::Region_GPU<int> *d_Send_Regions;
    hipMalloc(&d_Send_Regions, 24 * sizeof(commGPU::Region_GPU<int>));
    hipMemcpy(d_Send_Regions, Send_Regions, 24 * sizeof(commGPU::Region_GPU<int>), hipMemcpyHostToDevice);
    
    ChangeLattice_GPU *h_buffer_gpu;
    hipHostMalloc((void**)&h_buffer_gpu, receive_len * sizeof(ChangeLattice_GPU));
    init_ChangeLattice_GPU(buffer, h_buffer_gpu, receive_len);

    ChangeLattice_GPU *d_buffer;
    hipMalloc((void**)&d_buffer, sizeof(ChangeLattice_GPU) * receive_len);
    hipMemcpy(d_buffer, h_buffer_gpu, sizeof(ChangeLattice_GPU) * receive_len, hipMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (receive_len + blockSize - 1) / blockSize;
    if(gridSize == 0) gridSize = 1;

    hipLaunchKernelGGL(OnReceive2_surface_kernel, gridSize, blockSize, 0, 0,
        d_buffer,
        receive_len,
        dimension,
        sub_box_lattice_size[0],
        sub_box_lattice_size[1],
        sub_box_lattice_size[2],
        neighbour_local_sub_box[0],
        neighbour_local_sub_box[1],
        neighbour_local_sub_box[2],
        id,
        d_Send_Regions
    );
    
    hipDeviceSynchronize();
    hipFree(d_Send_Regions);
    hipFree(d_buffer);
    hipHostFree(h_buffer_gpu);
}

__global__ void OnReceive2_ghost_kernel(
    ChangeLattice_GPU *d_buffer,
    const int receive_len,
    const int dimension,
    const _type_lattice_count sub_box_lattice_size_0,
    const _type_lattice_count sub_box_lattice_size_1,
    const _type_lattice_count sub_box_lattice_size_2,
    const _type_lattice_count neighbour_local_sub_box_0,
    const _type_lattice_count neighbour_local_sub_box_1,
    const _type_lattice_count neighbour_local_sub_box_2,
    unsigned int id,
    commGPU::Region_GPU<int> *Send_Regions
){
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= receive_len) return;

    long int BCC_DBX = 2;

    if (dimension == 0) {
        if (id % 2 == 0) {
            d_buffer[index].x += BCC_DBX * sub_box_lattice_size_0;
        } else {
            d_buffer[index].x -= BCC_DBX * (sub_box_lattice_size_0 + (neighbour_local_sub_box_0 - sub_box_lattice_size_0));
        }
    } else if (dimension == 1) {
        if (id == 0 || id == 1 || id == 4 || id == 5) {
            d_buffer[index].y += sub_box_lattice_size_1;
        } else {
            d_buffer[index].y -= sub_box_lattice_size_1 + (neighbour_local_sub_box_1 - sub_box_lattice_size_1);
        }
    } else if (dimension == 2) {
        if (id < 4) {
            d_buffer[index].z += sub_box_lattice_size_2;
        } else {
            d_buffer[index].z -= sub_box_lattice_size_2 + (neighbour_local_sub_box_2 - sub_box_lattice_size_2);
        }
    }

    long int x = d_buffer[index].x;
    long int y = d_buffer[index].y;
    long int z = d_buffer[index].z;
    long int latti_id = getId(x, y, z);

    if (hash_set_contains(g_V_Hash, latti_id)) hash_set_remove_atom_op(g_V_Hash, latti_id);
    else if (hash_set_contains(g_Re_Hash, latti_id)) hash_set_remove_atom_op(g_Re_Hash, latti_id);
    else if (hash_set_contains(g_MoMo_Hash, latti_id)) hash_set_remove_atom_op(g_MoMo_Hash, latti_id);
    else if (hash_set_contains(g_MoRe_Hash, latti_id)) hash_set_remove_atom_op(g_MoRe_Hash, latti_id);

    switch (d_buffer[index].type) {
        case LatticeTypes::V: hash_set_insert_atom_op(g_V_Hash, latti_id); break;
        case LatticeTypes::Re: hash_set_insert_atom_op(g_Re_Hash, latti_id); break;
        case LatticeTypes::MoMo: hash_set_insert_atom_op(g_MoMo_Hash, latti_id); break;
        case LatticeTypes::MoRe: hash_set_insert_atom_op(g_MoRe_Hash, latti_id); break;
    }

    for (int sect = 0; sect < 8; sect++) {
        int base = sect * 7;
        for (int i = 0; i < 4; i++) {
            commGPU::Region_GPU<int> r = g_send_regions56[base + i];
            long int x_low = BCC_DBX * r.x_low;
            long int x_high = BCC_DBX * r.x_high;
            if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
                if (!hash_set_contains(&g_exchange_surface_x_Hash[sect], latti_id))
                    hash_set_insert_atom_op(&g_exchange_surface_x_Hash[sect], latti_id);
            }
        }
        for (int i = 0; i < 2; i++) {
            commGPU::Region_GPU<int> r = g_send_regions56[base + 4 + i];
            long int x_low = BCC_DBX * r.x_low;
            long int x_high = BCC_DBX * r.x_high;
            if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
                if (!hash_set_contains(&g_exchange_surface_y_Hash[sect], latti_id))
                    hash_set_insert_atom_op(&g_exchange_surface_y_Hash[sect], latti_id);
            }
        }
        commGPU::Region_GPU<int> r = g_send_regions56[base + 6];
        long int x_low = BCC_DBX * r.x_low;
        long int x_high = BCC_DBX * r.x_high;
        if (x >= x_low && x < x_high && y >= r.y_low && y < r.y_high && z >= r.z_low && z < r.z_high) {
            if (!hash_set_contains(&g_exchange_surface_z_Hash[sect], latti_id))
                hash_set_insert_atom_op(&g_exchange_surface_z_Hash[sect], latti_id);
        }
    }
}

void onReceive2_ghost_gpu(
    ChangeLattice *buffer,
    const int receive_len,
    const int dimension,
    const _type_lattice_count *sub_box_lattice_size, 
    const _type_lattice_count *neighbour_local_sub_box, 
    unsigned int id,
    const comm::ColoredDomain *p_domain
){
    commGPU::Region_GPU<int> Send_Regions[24];
    std::array<std::vector<comm::Region<comm::_type_lattice_coord>>, comm::DIMENSION_SIZE> send_regions;
    const int dims[comm::DIMENSION_SIZE] = {comm::DIM_X, comm::DIM_Y, comm::DIM_Z};

    for (int sect = 0; sect < 8; sect++) {
        for (int d = 0; d < commGPU::DIMENSION_SIZE; d++) {
            send_regions[d] = comm::fwCommSectorSendRegion(sect, dims[d], p_domain->lattice_size_ghost,
                                p_domain->local_split_coord, p_domain->local_sub_box_lattice_region);
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].x_low = send_regions[d][0].x_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].y_low = send_regions[d][0].y_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].z_low = send_regions[d][0].z_low;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].x_high = send_regions[d][0].x_high;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].y_high = send_regions[d][0].y_high;
            Send_Regions[sect * commGPU::DIMENSION_SIZE + d].z_high = send_regions[d][0].z_high;
        }
    }

    commGPU::Region_GPU<int> *d_Send_Regions;
    hipMalloc(&d_Send_Regions, 24 * sizeof(commGPU::Region_GPU<int>));
    hipMemcpy(d_Send_Regions, Send_Regions, 24 * sizeof(commGPU::Region_GPU<int>), hipMemcpyHostToDevice);
    
    ChangeLattice_GPU *h_buffer_gpu;
    hipHostMalloc((void**)&h_buffer_gpu, receive_len * sizeof(ChangeLattice_GPU));
    init_ChangeLattice_GPU(buffer, h_buffer_gpu, receive_len);

    ChangeLattice_GPU *d_buffer;
    hipMalloc((void**)&d_buffer, sizeof(ChangeLattice_GPU) * receive_len);
    hipMemcpy(d_buffer, h_buffer_gpu, sizeof(ChangeLattice_GPU) * receive_len, hipMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize = (receive_len + blockSize - 1) / blockSize;
    if(gridSize == 0) gridSize = 1;

    hipLaunchKernelGGL(OnReceive2_ghost_kernel, gridSize, blockSize, 0, 0,
        d_buffer,
        receive_len,
        dimension,
        sub_box_lattice_size[0],
        sub_box_lattice_size[1],
        sub_box_lattice_size[2],
        neighbour_local_sub_box[0],
        neighbour_local_sub_box[1],
        neighbour_local_sub_box[2],
        id,
        d_Send_Regions
    );
    
    hipDeviceSynchronize();
    hipFree(d_Send_Regions);
    hipFree(d_buffer);
    hipHostFree(h_buffer_gpu);
}

void onSend2_ghost_gpu(ChangeLattice *buffer, int dim_id, unsigned int next_sector_id, int *send_len) {
    int blockSize = 256;
    int gridSize = 128;

    ChangeLattice_GPU *d_buffer;
    unsigned long long *d_count;
    size_t buffer_size = 20000 * sizeof(ChangeLattice_GPU); 
    hipMalloc(&d_buffer, buffer_size);
    hipMalloc(&d_count, sizeof(unsigned long long));
    hipMemset(d_count, 0, sizeof(unsigned long long));

    unsigned long long capacity = (unsigned long long)(buffer_size / sizeof(ChangeLattice_GPU));
    hipLaunchKernelGGL(onsend2_get_surface_device, gridSize, blockSize, 0, 0, dim_id, next_sector_id, d_buffer, d_count, capacity);
    
    unsigned long long count;
    hipMemcpy(&count, d_count, sizeof(unsigned long long), hipMemcpyDeviceToHost);
    if (count > capacity) count = capacity;
    *send_len = (int)count;

    if (count > 0) {
        ChangeLattice_GPU *h_buffer_gpu;
        hipHostMalloc((void**)&h_buffer_gpu, count * sizeof(ChangeLattice_GPU));
        hipMemcpy(h_buffer_gpu, d_buffer, count * sizeof(ChangeLattice_GPU), hipMemcpyDeviceToHost);
        
        for(int i=0; i<count; i++) {
            buffer[i].x = h_buffer_gpu[i].x;
            buffer[i].y = h_buffer_gpu[i].y;
            buffer[i].z = h_buffer_gpu[i].z;
            // buffer[i].type._type = h_buffer_gpu[i].type;
            buffer[i].type._type = static_cast<LatticeTypes::lat_type>(h_buffer_gpu[i].type);
        }
        hipHostFree(h_buffer_gpu);
    }

    hipFree(d_buffer);
    hipFree(d_count);
}



