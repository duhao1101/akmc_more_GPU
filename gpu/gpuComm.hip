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
