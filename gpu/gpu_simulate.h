#ifndef GPU_SIMULATE_H
#define GPU_SIMULATE_H

#include "hip/hip_runtime.h"
#include <hip/hip_runtime.h>
#include "gpuError.h"
#include "DeviceVacRatesSolver.h"
#include <cassert>
#include <iostream>
#include <hiprand/hiprand_kernel.h>
#include "global_var.h"
#include <rccl/rccl.h>


#include <logs/logs.h>
#include "../models/abvi/kmc.h"
#include "../models/abvi/box.h"
#include "../models/abvi/rate/vacancy_rates_solver.h"
#include "../models/abvi/defect/vacancy_list.h"
#include "../models/abvi/rate/bonds/pair_bond.hpp"
#include "../models/abvi/rate/rates_types.h"
#include "../models/abvi/event.h"

#include "../src/type_define.h"
#include "../src/lattice/lattice.h"
#include "../src/lattice/lattices_list.h"
#include "../src/lattice/lattice_types.h"
#include "../src/lattice/lattice_list_meta.h"

void recb_solver_GPU(
                    const unsigned int& sector_id,long int arr_size,
                    long int *&h_ghost_Hash,long int *&h_surface_Hash,
                    long int *&h_ghost_type, long int *&h_surface_type,
                    int *sizes
                  );
double calculate_GPU(_type_lattice_id *vac_idArray,  const _type_lattice_count& vac_count);

void selectAndPerformEventGPU(double excepted_rand, int rank, _type_lattice_count step, int sect,
                              std::array<std::unordered_set<_type_lattice_id>, 7>& exchange_ghost, const unsigned int sector_id,
                              std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_x, 
                              std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_y,
                              std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_z,
                              std::array<comm::Region<comm::_type_lattice_size>, 56>& ghost_region);



void initialize_gpu(int process_rank);
void init_gpu_comm(int rank, int nranks);
void finalize_gpu_comm();

void clear_exchange_ghost_gpu();
void clear_exchange_surface_gpu();

void onsend2_gpu(int dim_id,unsigned int next_sector_id);

extern ncclComm_t gpu_comm;

namespace gpuComm {
hipStream_t stream();
ncclResult_t barrier(hipStream_t s);
void initSendRegions(hipStream_t s);

bool ensureBuffer(void **d_ptr, size_t *capacity_bytes, size_t need_bytes, int device_id, const char *label);
ncclResult_t sendRecvU64(const unsigned long long *send_u64, int peer_send, unsigned long long *recv_u64, int peer_recv, hipStream_t s);
ncclResult_t sendRecvBytes(const void *sendbuf, size_t send_bytes, int peer_send, void *recvbuf, size_t recv_bytes, int peer_recv, hipStream_t s);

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

void gpu_final();

void gpu_prepare(double& v, double& T, LatticesList *p_list, comm::ColoredDomain *_p_domain,
                std::vector<long int> pair_atoms
                );

void exchange_lattices(dev_event* h_event);

void add_surface(_type_lattice_id& surface_id,
                 std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_x, 
                 std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_y,
                 std::array<std::unordered_set<_type_lattice_id>, 8>& exchange_surface_z);
                 
void output_time();

__device__ LatticeTypes::lat_type getType(const long int& id);

void transferBufferToGPU(ChangeLattice *buffer, int receive_len, const int dimension,
  const _type_lattice_count *sub_box_lattice_size, const _type_lattice_count *neighbour_local_sub_box, unsigned int id);
void transferBufferToGPU2(ChangeLattice *buffer, int receive_len, const int dimension,
  const _type_lattice_count *sub_box_lattice_size, const _type_lattice_count *neighbour_local_sub_box, unsigned int next_id);

void addexchange_ghost_gpu(int ghost_id, _type_lattice_id latticeId);
// __global__ void calcExchangePairs(dev_meta meta,long int *Pair_Atoms,
//                             HIPHashSet *MoRe_Hash,HIPHashSet *MoMo_Hash,
//                             HIPHashSet *Re_Hash,HIPHashSet *V_Hash,
//                             HIPHashSet *Busy_Set,
//                             HIPHashSet *ghost_Hash,HIPHashSet *surface_Hash
// );

// __device__ int isSurfaceLat(_type_lattice_id lid);

// __device__ int isGhostLat(_type_lattice_id lid);

// __device__ void getCoordByLId(_type_lattice_id lid, _type_lattice_coord *x, _type_lattice_coord *y,
//                             _type_lattice_coord *z);

// __device__ float randomFloat(unsigned long long seed);

// __device__ void getRandomLattice(const _type_lattice_coord& x, const _type_lattice_coord& y, const _type_lattice_coord& z,
//                                 _type_lattice_coord& temp_x, _type_lattice_coord& temp_y, _type_lattice_coord& temp_z, const int& randomValue){

// __device__ int randomInt(unsigned long long seed,int min,int max);

// __device__ void get2nn(_type_lattice_coord x, _type_lattice_coord y, _type_lattice_coord z,
//                               dev_nnLattice *_2nn_list);

// __device__ void get1nn(_type_lattice_coord x, _type_lattice_coord y, _type_lattice_coord z,
//                   dev_nnLattice *_1nn_list);

// __device__ void getnnlattice(_type_lattice_id latti_id, dev_nnLattice *_1nn_list_lattice);

// __device__ _type_lattice_id getId(_type_lattice_size x,_type_lattice_size y,_type_lattice_size z);

// __device__ LatticeTypes::lat_type getType(const _type_lattice_id& id);

// __global__ void setGlobalPointer(dev_meta meta,
//                             HIPHashSet *MoRe_Hash,HIPHashSet *MoMo_Hash,
//                             HIPHashSet *Re_Hash,HIPHashSet *V_Hash,HIPHashSet *Busy_Set);

// __device__ int hash_set_contains(const int* table, _type_lattice_id key);

// __device__ int hash_set_insert(int* table, _type_lattice_id key);

// __device__ int hash_set_remove(int* table, _type_lattice_id key);
#endif /*GPU_SIMULATE_H*/
