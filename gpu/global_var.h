#ifndef GLOBAL_VAR_H
#define GLOBAL_VAR_H

#include "gpu_types.h"
#define debug_gpu true
// __device__ static GPUHashSet *g_MoRe_Hash;
// __device__ static GPUHashSet *g_MoMo_Hash;
// __device__ static GPUHashSet *g_Re_Hash;
// __device__ static GPUHashSet *g_V_Hash;
// __device__ static dev_meta *g_meta;
// __device__ static GPUHashSet *g_Busy_Set;
// __device__ static GPUHashSet *g_surface_Hash;
// __device__ static GPUHashSet *g_ghost_Hash; 
extern __device__ GPUHashSet *g_MoRe_Hash;
extern __device__ GPUHashSet *g_MoMo_Hash;
extern __device__ GPUHashSet *g_Re_Hash;
extern __device__ GPUHashSet *g_V_Hash;
extern __device__ dev_meta *g_meta;
extern __device__ GPUHashSet *g_Busy_Set;
extern __device__ GPUHashSet *g_surface_Hash;
extern __device__ GPUHashSet *g_ghost_Hash; 
//这个是一维的,上面的这个只是缓冲数据而不是真正的ghost/surface区存储
// __device__ static long int  *g_Pair_Atoms;
extern __device__ long int  *g_Pair_Atoms;
//这个是多维的数组
// 使用一级指针指向展平的连续内存区域，代替低效的二级指针（指针数组）
constexpr int GHOST_HASH_SIZE = 7;
constexpr int SURFACE_HASH_SIZE = 8;

// __device__ static GPUHashSet g_exchange_ghost_Hash[GHOST_HASH_SIZE];
// __device__ static GPUHashSet g_exchange_surface_x_Hash[SURFACE_HASH_SIZE];
// __device__ static GPUHashSet g_exchange_surface_y_Hash[SURFACE_HASH_SIZE];
// __device__ static GPUHashSet g_exchange_surface_z_Hash[SURFACE_HASH_SIZE];
extern __device__ GPUHashSet g_exchange_ghost_Hash[GHOST_HASH_SIZE];
extern __device__ GPUHashSet g_exchange_surface_x_Hash[SURFACE_HASH_SIZE];
extern __device__ GPUHashSet g_exchange_surface_y_Hash[SURFACE_HASH_SIZE];
extern __device__ GPUHashSet g_exchange_surface_z_Hash[SURFACE_HASH_SIZE];


// static long int arr_size;
// static long int pair_atoms_size;
extern long int arr_size;
extern long int pair_atoms_size;


// namespace commGPU {
//     constexpr unsigned int DIMENSION_SIZE = 3;

//     constexpr unsigned int DIM_X = 0;
//     constexpr unsigned int DIM_Y = 1;
//     constexpr unsigned int DIM_Z = 2;
  
//     template <typename T> struct Region_GPU {
//         T x_low, y_low, z_low;
//         T x_high, y_high, z_high;

//         __host__ __device__ Region_GPU()
//             : x_low(0), y_low(0), z_low(0), x_high(0), y_high(0), z_high(0) {}

//         __host__ __device__ Region_GPU(T xl, T yl, T zl, T xh, T yh, T zh)
//             : x_low(xl), y_low(yl), z_low(zl), x_high(xh), y_high(yh), z_high(zh) {}

//         __host__ __device__ inline bool isIn(const T x, const T y, const T z) const {
//             return x >= x_low && x < x_high && y >= y_low && y < y_high && z >= z_low && z < z_high;
//         }
//     };

//     /**
//      * return table of sending regions of each sectors in each dimension.
//      */
//     __host__ __device__ Region_GPU<int>* fwCommSectorSendRegion_GPU(
//         const unsigned int sector_id, const unsigned int dim,
//         const int ghost_size[3], const int split_coord[3],
//         const Region_GPU<int> local_box_region);

//     /**
//      * similar as above, but it returns receive regions for specified sector at a dimension.
//      */
//     __host__ __device__ Region_GPU<int>* fwCommSectorRecvRegion_GPU(
//         const unsigned int sector_id, const unsigned int dim,
//         const int ghost_size[3], const int split_coord[3],
//         const Region_GPU<int> local_box_region);
// }

// typedef int _type_lattice_size_GPU;
// typedef _type_lattice_size_GPU _type_lattice_coord_GPU;
// // Pointer to a flattened array of Regions on GPU
// typedef commGPU::Region_GPU<_type_lattice_size_GPU>* type_comm_lat_regions;
// typedef commGPU::Region_GPU<_type_lattice_size_GPU>* type_comm_lat_regions_GPU[3];
#endif /* GLOBAL_VAR_H */