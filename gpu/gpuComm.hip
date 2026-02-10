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
