// =======================================================
// 存放所有公用结构体
// =======================================================
#ifndef GPU_TYPES_H
#define GPU_TYPES_H

#include <hip/hip_runtime.h>
#include "../src/type_define.h"
#include "../src/lattice/lattice_types.h"

namespace commGPU {
    constexpr unsigned int DIMENSION_SIZE = 3;

    constexpr unsigned int DIM_X = 0;
    constexpr unsigned int DIM_Y = 1;
    constexpr unsigned int DIM_Z = 2;
  
    template <typename T> struct Region_GPU {
        T x_low, y_low, z_low;
        T x_high, y_high, z_high;

        // __host__ __device__ Region_GPU()
        //     : x_low(0), y_low(0), z_low(0), x_high(0), y_high(0), z_high(0) {}
        __host__ __device__ Region_GPU() = default;

        __host__ __device__ Region_GPU(T xl, T yl, T zl, T xh, T yh, T zh)
            : x_low(xl), y_low(yl), z_low(zl), x_high(xh), y_high(yh), z_high(zh) {}

        __host__ __device__ inline bool isIn(const T x, const T y, const T z) const {
            return x >= x_low && x < x_high && y >= y_low && y < y_high && z >= z_low && z < z_high;
        }
    };

    /**
     * return table of sending regions of each sectors in each dimension.
     */
    __host__ __device__ Region_GPU<int>* fwCommSectorSendRegion_GPU(
        const unsigned int sector_id, const unsigned int dim,
        const int ghost_size[3], const int split_coord[3],
        const Region_GPU<int> local_box_region);

    /**
     * similar as above, but it returns receive regions for specified sector at a dimension.
     */
    __host__ __device__ Region_GPU<int>* fwCommSectorRecvRegion_GPU(
        const unsigned int sector_id, const unsigned int dim,
        const int ghost_size[3], const int split_coord[3],
        const Region_GPU<int> local_box_region);
}

typedef int _type_lattice_size_GPU;
typedef _type_lattice_size_GPU _type_lattice_coord_GPU;
// Pointer to a flattened array of Regions on GPU
typedef commGPU::Region_GPU<_type_lattice_size_GPU>* type_comm_lat_regions;
typedef commGPU::Region_GPU<_type_lattice_size_GPU>* type_comm_lat_regions_GPU[3];

//DEVICE 的结构体
struct dev_Vacancy {
    // LatticeTypes type;
    int id;
    double rates[8];
};

struct dev_nnLattice {
    LatticeTypes type;
    int id;
};

struct dev_event {
    long int from_id;
    long int to_id;
    LatticeTypes to_type;
};

struct dev_Lattice{
    LatticeTypes::lat_type type;
    long int id;
};

struct dev_atom{
    int atom_id;
    LatticeTypes::lat_type atom_type;
    int atom12nn[14];
    LatticeTypes::lat_type atom12nn_type[14];

    int atom1nn[8];
    LatticeTypes::lat_type atom1nn_type[8];
    int atom2nn[6];
    LatticeTypes::lat_type atom2nn_type[6];
    int random_num1;
    double ranmov;

    int out_sector;
    int exchange;
    int exchange_id;
    LatticeTypes::lat_type exchange_type;

    int numRe;
    int numSIA;
};


struct dev_meta{
    _type_lattice_coord size_x, size_y, size_z;

  /**
   * \brief the lattice size of simulation box in each dimension on current
   * process. \note the box_x is two times then real box size (without ghost
   * area) due to BCC structure. box_y and box_z is the same as the real
   * lattice size (without ghost area).
   */
   _type_lattice_coord box_x, box_y, box_z;

  /**
   * \brief the lattice size of global simulation box in each dimension.
   */
  _type_lattice_coord g_box_x, g_box_y, g_box_z;

  /**
   * \brief the baseline coordinate of current process at each dimension for
   * setting global lattice id.
   */
  _type_lattice_coord g_base_x, g_base_y, g_base_z;

  /**
   * \brief the ghost lattice size of lattice lists array in each dimension
   * \note the ghost_x is two times then real lattice size.
   */
  _type_lattice_coord ghost_x, ghost_y, ghost_z;

  // the max local lattice id in box.
  int _max_id;

  // global id = local id + local_base_id
  int local_base_id = 0;

  _type_lattice_coord regions[48];

   _type_lattice_size_GPU sector_lattice_size_GPU[3];
   _type_lattice_coord_GPU local_split_coord_GPU[3];
   commGPU::Region_GPU<_type_lattice_coord_GPU> local_sub_box_lattice_region_GPU;
};

struct GPUHashSet {
    long int* keys;  // 存储集合元素的数组
    int capacity;  // 哈希表总容量//TODO:capcity 需要改long?
    long int empty_flag;  // 空槽标记值
    long int tombstone_flag;  // 删除标记值
};

#endif /* GPU_TYPES_H */