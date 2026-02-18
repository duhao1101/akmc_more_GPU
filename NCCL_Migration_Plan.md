# GPU 全驻留 NCCL 通信替换计划 (API 与流程详解版)

本计划旨在将 `SubLattice::startTimeLoopGPU` 中的通信逻辑彻底重构为 **GPU 全驻留 (GPU-Resident)** 模式，且 **Buffer 结构与打包逻辑严格对齐 CPU 实现**。

## 1. 核心设计原则

1.  **Buffer Structure Alignment**: 
    *   **CPU 方式**：`[data_segment_1, data_segment_2, ..., count_info]`。
    *   **GPU 方式**：完全一致。`d_buffer` 存储线性排列的原子数据，**最后一个元素** (或最后几个字节) 存储各分段的 `count` (x/y/z counts)。
    *   **优势**：接收端解析逻辑可直接复用 CPU 版本的“尾部读取 count -> 分段解析”思想，无需额外的 `count` 数组传输。

2.  **Zero-Copy Payload**: 打包后，buffer 已包含数据和 count，直接通过 NCCL 发送整个 buffer (size = data_len + 1)。接收端收到后，Kernel 直接读取尾部 count 进行解包。
3.  **No Handshake Needed (Optimization)**: 如果采用 Region 上限作为 buffer 大小（且 NCCL 传输固定大小），甚至可以**完全消除 CPU 握手**。但为了带宽效率，仍建议进行一次极轻量的 `MPI_Irecv` 交换 buffer 总长度 `total_len`。

## 2. API 清单与设计

### 2.1 新增/修改的核心函数 (in `gpuComm.hip` / `gpu_simulate.h`)

#### A. 打包函数 (Pack)
```cpp
/**
 * @brief 在 GPU 上打包 Ghost 数据，并在 Buffer 尾部附加计数信息。
 * 
 * @param d_buffer [Out] 设备端缓冲区指针 (ChangeLattice_GPU*)
 * @param capacity [In] 缓冲区最大容量 (元素个数)
 * @param dim_id [In] 当前处理的维度 (0=X, 1=Y, 2=Z)
 * @param next_sector_id [In] 目标 Sector ID
 * @param d_total_count_out [Out] 设备端指针，用于回传打包后的总元素个数 (含尾部 count)
 * @param stream [In] HIP 流
 */
void onSend2_ghost_device_aligned(
    ChangeLattice_GPU *d_buffer, 
    size_t capacity, 
    int dim_id, 
    unsigned int next_sector_id, 
    unsigned long long *d_total_count_out, 
    hipStream_t stream
);
```

#### B. 解包函数 (Unpack)
```cpp
/**
 * @brief 在 GPU 上解包数据，自动读取 Buffer 尾部的分段计数信息。
 * 
 * @param d_buffer [In] 设备端缓冲区指针 (含数据 + 尾部 count)
 * @param total_len [In] 缓冲区总长度 (含尾部 count)
 * @param dimension [In] 当前维度
 * @param sub_box_lattice_size [In] 
 * @param neighbour_local_sub_box [In]
 * @param id [In] 邻居 ID
 * @param d_Send_Regions [In] 预先上传到 GPU 的 Region 信息
 * @param stream [In] HIP 流
 */
void onReceive2_ghost_device_aligned(
    const ChangeLattice_GPU *d_buffer, 
    int total_len, 
    int dimension,
    const _type_lattice_count *sub_box_lattice_size, 
    const _type_lattice_count *neighbour_local_sub_box, 
    unsigned int id,
    const commGPU::Region_GPU<int> *d_Send_Regions,
    hipStream_t stream
);
```

#### C. 缓冲区管理类 (Buffer Manager)
```cpp
class GpuCommBuffer {
public:
    void ensureCapacity(size_t new_cap); // 指数扩容
    ChangeLattice_GPU* getDevicePtr();
    size_t getCapacity() const;
    // ...
private:
    ChangeLattice_GPU* d_ptr = nullptr;
    size_t capacity = 0;
};
```

### 2.2 辅助函数 (Helpers)

*   `init_gpu_comm_regions()`: 初始化并上传 `Send_Regions` 到 GPU 常驻内存。
*   `check_nccl_result()`: NCCL 错误检查宏。

## 3. 端到端通信流程 (The Workflow)

以下流程将在 `SubLattice::startTimeLoopGPU` 的通信阶段（如 `syncSimRegions` 替代部分）执行。假设当前处理维度 `d` (X/Y/Z) 和邻居 `peer`。

```mermaid
sequenceDiagram
    participant Host as CPU Host
    participant Stream as GPU Stream
    participant Peer as Remote GPU
    
    Note over Host, Stream: 阶段 1: 异步打包 (Async Pack)
    Host->>Stream: Launch onSend2_ghost_device_aligned(...)
    Stream->>Stream: Kernel: 遍历 Hash -> 填充 Buffer -> 写入 Tail Count
    Stream->>Host: hipMemcpyAsync(h_send_len, d_total_count_out, D2H)
    
    Note over Host: 阶段 2: 握手 (Handshake)
    Host->>Host: hipStreamSynchronize(Stream) // 等待长度
    Host->>Host: MPI_Irecv(h_recv_len, peer) / MPI_Isend(h_send_len, peer)
    Host->>Host: MPI_Wait(...)
    
    Note over Host, Stream: 阶段 3: NCCL 传输
    Host->>Host: RecvBuffer.ensureCapacity(h_recv_len)
    Host->>Stream: ncclGroupStart()
    Host->>Stream: ncclSend(SendBuffer.d_ptr, h_send_len * sizeof(T), peer)
    Host->>Stream: ncclRecv(RecvBuffer.d_ptr, h_recv_len * sizeof(T), peer)
    Host->>Stream: ncclGroupEnd()
    
    Note over Host, Stream: 阶段 4: 异步解包 (Async Unpack)
    Host->>Stream: Launch onReceive2_ghost_device_aligned(...)
    Stream->>Stream: Kernel: 读 Tail -> 计算 Offsets -> 并行解包 -> 插入 Hash
    
    Note over Host: 流程结束，进入下一维度/邻居
```

## 4. 详细实施步骤

### 4.1 基础设施准备 (Infrastructure)

在 `gpu_simulate.h` / `gpuComm.hip` 中：

*   **Buffer 布局约定**：
    *   `ChangeLattice_GPU` 数组。
    *   有效数据范围：`[0, total_count - 1]`。
    *   **Count 信息**：存储在 `d_buffer[total_count]` 位置（需确保 buffer 分配时多留一个 slot）。
    *   **Count 内容**：由于 `ChangeLattice_GPU` 结构体较大，足以存储 3 个 `int` (x/y/z counts)。我们可以重载 `ChangeLattice_GPU` 的某个字段或强制类型转换来存放这 3 个计数。

*   **改造 Pure Device 接口**：
    *   `pack_ghost_data_kernel<<<...>>>`: 
        *   遍历 Hash 表，原子添加索引，填充数据。
        *   **关键修改**：Kernel 结束时，由一个线程将 `count_x, count_y, count_z` 写入 `d_buffer` 的末尾位置。
    *   `unpack_ghost_data_kernel<<<...>>>`: 
        *   **关键修改**：首先读取 `d_buffer` 末尾的 count 信息。
        *   根据 count 计算各分段偏移，并行解包。

### 4.2 通信流程重构 (The Pipeline)

将 `syncSimRegions` 重写为以下流水线（以 X 维度为例）：

#### 阶段 1: 异步打包 (Async Pack)
1.  启动 `pack_ghost_data_kernel` (在 `comm_stream`)。
2.  Kernel 内部维护三个计数器 (`d_atomic_counts[3]`)。
3.  Kernel 结尾：将 `d_atomic_counts` 写入 `d_buffer[total_data_len]`。
4.  **Buffer 总长度**：`send_len = total_data_len + 1` (单位：`ChangeLattice_GPU`)。
5.  将 `send_len` 拷贝回 Host (4 字节，用于 NCCL 长度)。

#### 阶段 2: 大小握手 (Size Handshake)
1.  `hipStreamSynchronize` (等待 `send_len`)。
2.  `MPI_Irecv/Isend` 交换 `h_send_len` 和 `h_recv_len`。
    *   *注意：这里交换的是 buffer 的总长度（含尾部 count），不是各分段的原子数。*

#### 阶段 3: NCCL 传输 (NCCL Transfer)
1.  检查 `d_recv_buffer` 容量，若不足 `h_recv_len` 则扩容。
2.  `ncclGroupStart()`
3.  `ncclSend(d_send_buffer, h_send_len * sizeof(T), ...)` 
4.  `ncclRecv(d_recv_buffer, h_recv_len * sizeof(T), ...)`
5.  `ncclGroupEnd()`

#### 阶段 4: 异步解包 (Async Unpack)
1.  启动 `unpack_ghost_data_kernel` (在 `comm_stream`)。
2.  Kernel 线程 0 读取 `d_recv_buffer[h_recv_len - 1]` 获取 `cx, cy, cz`。
3.  根据 `cx, cy, cz` 计算偏移，并行读取 `[0, cx)`, `[cx, cx+cy)` ... 进行解包。

## 5. 预期收益

*   **一致性**：GPU 实现逻辑与 CPU `SimSyncPacker` 高度一致，降低维护认知负担。
*   **通信效率**：元数据随 payload 一起传输，减少握手复杂度。
