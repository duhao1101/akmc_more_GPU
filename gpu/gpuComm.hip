#include <rccl/rccl.h>
#include <mpi.h>
#include <stdio.h>
#include "gpu_simulate.h"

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

