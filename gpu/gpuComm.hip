#include <rccl/rccl.h>
#include <mpi.h>
#include <stdio.h>
#include "gpu_simulate.h"
#include "global_var.h"

ncclComm_t gpu_comm;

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
    for(int i=0;i<exchange_ghost_session_size;i++){
        g_exchange_ghost_Hash[i]->clear();
    }
}

void clear_exchange_surface_gpu(){
    for(int i=0;i<exchange_surface_session_size;i++){
        g_exchange_surface_x_Hash[i]->clear();
        g_exchange_surface_y_Hash[i]->clear();
        g_exchange_surface_z_Hash[i]->clear();
    }
}

__global__ void syncSimRegions_gpu(int sector_id,int next_sector_id){
    const int dims[commGPU::DIMENSION_SIZE] = {commGPU::DIM_X,commGPU::DIM_Y,commGPU::DIM_Z};

    type_comm_lat_regions_GPU send_regions;
    type_comm_lat_regions_GPU recv_regions;

    for (int d = 0; d < commGPU::DIMENSION_SIZE; d++) {
    // cur_sector.id是当前扇区的id
    send_regions[d] = commGPU::fwCommSectorRecvRegion_GPU(cur_sector.id, dims[d], p_domain->lattice_size_ghost,
                                                   p_domain->local_split_coord, p_domain->local_sub_box_lattice_region);
    }
}

namespace commGPU {
    __host__ Region_GPU<int>* fwCommSectorSendRegion_GPU(
        const unsigned int sector_id, const unsigned int dim,
        const int ghost_size[3], const int split_coord[3],
        const Region_GPU<int> local_box_region) {
        
    }

    __host__ __device__ Region_GPU<int>* fwCommSectorRecvRegion_GPU(
        const unsigned int sector_id, const unsigned int dim,
        const int ghost_size[3], const int split_coord[3],
        const Region_GPU<int> local_box_region) {
        return nullptr;
    }
}
