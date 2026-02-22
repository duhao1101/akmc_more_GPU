# set binary path and lib storage path for compiled binary.
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_BINARY_DIR}/bin)
set(LIBRARY_OUTPUT_PATH ${PROJECT_BINARY_DIR}/lib)


add_library(${KMC_GPU_LIB_NAME} STATIC
        global_var.h
        print_function.hip
        gpu_simulate.hip
        gpu_simulate.h
        gpuError.hip
        gpuError.h
        DeviceVacRatesSolver.h
        DeviceVacRatesSolver.cpp
        # cal_utils.h
        # gpu_hash_op.h
        gpuComm.hip
        )

set_target_properties(${KMC_GPU_LIB_NAME} PROPERTIES HIP_SEPARABLE_COMPILATION ON)
target_compile_options(${KMC_GPU_LIB_NAME} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fgpu-rdc> -D__HIP_PLATFORM_HCC__= -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP  -D__HIP__ -D__HIP_PLATFORM_AMD__= -I"${ROCM_PATH}/hip/include" -I"${ROCM_PATH}/llvm/lib/clang/14.0.0" -I${ROCM_PATH}/hsa/include -I${ROCM_PATH}/rccl/include)

target_include_directories(${KMC_GPU_LIB_NAME} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
        ${ROCM_PATH}/rccl/include
        )

target_link_libraries(${KMC_GPU_LIB_NAME} 
        ${PKMC_LIB_NAME}
        ${ROCM_PATH}/rccl/lib/librccl.so
        )
# 用于处理静态库内部的设备代码链接
target_link_options(${KMC_GPU_LIB_NAME} PRIVATE -fgpu-rdc)

# install bin and libs
install(TARGETS ${KMC_GPU_LIB_NAME}
        RUNTIME DESTINATION bin
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        )

# install header.
install(DIRECTORY "./"
        DESTINATION "include"
        FILES_MATCHING
        PATTERN "*.h"
        PATTERN "*.hpp"
        )
