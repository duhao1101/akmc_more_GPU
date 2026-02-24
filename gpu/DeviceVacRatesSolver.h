#ifndef DEVICEVACRATESSOVLER_H
#define DEVICEVACRATESSOVLER_H

#define __HIP_PLATFORM_AMD__   

#include "gpu_types.h"
// #include "../src/lattice/lattice_types.h"
#include "../src/lattice/lattice.h"
// #include "gpu_simulate.h"
// #include <hip/hip_runtime.h>
#include "gpuError.h"
// #include "../src/type_define.h"
#include <unordered_set>

#define NN_TOTAL 126
#define RE_SCALE_SIZE 1.2
#define STREAM_SIZE 4



class HIPHashSet {
private:
    GPUHashSet h_table;  // 主机端结构体
    GPUHashSet* d_table; // 设备端结构体指针
    const long int INIT_FLAG = -1;  // 空槽标记
    const long int TOMBSTONE = -2;  // 删除标记

public:
    HIPHashSet(const std::unordered_set<long int>& cpu_set);
    HIPHashSet(const std::unordered_set<long int>& cpu_set,int size);
    HIPHashSet(int size);
    void clear();
    void copyToHost(std::unordered_set<_type_lattice_id> &cpu_hash);
    ~HIPHashSet();

    // 返回设备端指针
    GPUHashSet* device_ptr() { return d_table; }
    
};

int init_ChangeLattice_GPU(ChangeLattice *buffer,ChangeLattice_GPU *h_buffer,int len);
#endif /* DEVICEVACRATESSOVLER_H */