# GPU 通信版 vs CPU 通信版：整体流程对比

本文对比 `SubLattice::startTimeLoop`（CPU+MPI 通信）与 `SubLattice::startTimeLoopGPU`（GPU+NCCL 通信）在“同步模拟区(sim) / 同步幽灵区(ghost)”两类通信上的整体流程、缓冲区组织方式以及数据移动路径。

## 1. CPU 通信版（MPI）

入口：[`startTimeLoop`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L70-L200)

### 1.1 Sim 同步：`syncSimRegions` + `SimSyncPacker`

位置：[`syncSimRegions`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L350-L529)，Packer：[`SimSyncPacker`](file:///C:/Users/99443/Documents/kmcs/kmc/src/pack/sim_sync_packer.cpp#L49-L206)

- 发送端
  - 计算本维度待发送条目数：`sendLength2(dim, exchange_ghost, surface[next_sector])`。
  - 在 CPU 上分配 `ChangeLattice* send_buff`，并调用 `onSend2` 将“离散集合(unordered_set)”序列化到线性数组。
  - 发送缓冲区布局（与代码一致）：
    - `send_buff[0..N-2]` 为数据条目
    - `send_buff[N-1]` 为尾部计数 `send_count(x,y,z)`（用于接收端做分段归类）
- 接收端
  - 使用 `MPI_Probe + MPI_Get_count` 动态探测接收长度，然后 `MPI_Irecv` 分配 `ChangeLattice* receive_buff` 接收。
  - 调用 `packer.transfer_buffer_to_GPU(...)` / `packer.onReceive2(...)` 进行数据应用与后处理（包括更新 surface/ghost 相关集合）。

### 1.2 Ghost 同步：`syncNextSectorGhostRegions` + `GhostSyncPacker`

位置：[`syncNextSectorGhostRegions`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L732-L840)，Packer：[`GhostSyncPacker`](file:///C:/Users/99443/Documents/kmcs/kmc/src/pack/ghost_sync_packer.cpp#L21-L47)

- 发送端
  - `sendLength2(dim, surface_x/y/z[next_sector])` 返回集合大小。
  - CPU 上分配 `ChangeLattice* send_buff` 并用 `onSend2` 写入线性数组（该通路不带尾部计数）。
- 接收端
  - 同样通过 `MPI_Probe + MPI_Get_count` 获取长度后接收。
  - `transfer_buffer_to_GPU2(...)` / `onReceive2(...)` 将数据应用到后续计算所需的数据结构。

## 2. GPU 通信版（NCCL）

入口：[`startTimeLoopGPU`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L24-L69)

### 2.1 关键变化

- 通信后端：从 `MPI_Isend/Irecv/Probe/Get_count/Wait` 改为 `ncclSend/ncclRecv/ncclAllReduce`（通过 `gpuComm` 封装）。
- 缓冲区驻留：发送/接收缓冲区均为设备端 `ChangeLattice_GPU*`，由 `gpuComm::ensureBuffer` 管理容量复用。
- 长度获取：由于 NCCL P2P 需要先在 host 侧提供 `count` 参数，GPU 版采用“两阶段”：
  - 第 1 阶段：NCCL 交换 `uint64 send_len`（设备端标量）；
  - 第 2 阶段：host 侧仅拷回 8 字节长度，用于 `ensureBuffer` 与发起 payload 的 `ncclSend/ncclRecv`（payload 始终在 GPU 上）。

### 2.2 Region 表与 surface 归类

CPU 的 `SimSyncPacker::onReceive2` 会对每个 sector、每个维度遍历完整的 forwarding regions 列表（X 维 4 段、Y 维 2 段、Z 维 1 段），以把更新后的 lattice 归入对应的 surface 集合：
- 参见：[`SimSyncPacker::onReceive2` 对 send_regions 的双层遍历](file:///C:/Users/99443/Documents/kmcs/kmc/src/pack/sim_sync_packer.cpp#L292-L320)

GPU 版在 [`gpuComm.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip) 中引入了 56 个 region（8 sector × (4+2+1)）的设备端常驻表，并在接收 kernel 内按相同的“全 region 遍历”方式完成归类，从而在语义上对齐 CPU 流程。

### 2.3 Sim 同步（GPU 对齐 CPU 的尾部计数布局）

实现位置：[`gpuComm.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip)

- 长度计算（设备端）：
  - `gpuComm::calcSimSendLen(dim, next_sector_id, d_send_len, stream)`：在 GPU 上统计各参与集合的有效元素数量，并设置 `d_send_len = payload + 1`（尾部计数位）。
- 打包（设备端）：
  - `gpuComm::packSim(d_send_buf, capacity_elems, dim, next_sector_id, d_len_out, stream)`
  - 发送缓冲区布局与 CPU 一致：`[data..., tail_count(x,y,z)]`
- 通信（NCCL）：
  - 先交换长度：`gpuComm::sendRecvU64(d_send_len, peer_send, d_recv_len, peer_recv, stream)`
  - 再发送 payload：`gpuComm::sendRecvBytes(d_send_buf, send_bytes, peer_send, d_recv_buf, recv_bytes, peer_recv, stream)`
- 解包（设备端）：
  - `gpuComm::unpackSim(d_recv_buf, recv_len, dim, ..., id=cur_sector.id, stream)`
  - 接收 kernel 从 `d_buffer[receive_len-1]` 读取 `cx,cy,cz`，用于与 CPU 相同的“分段归类/插入 ghost hash”的逻辑。

### 2.4 Ghost 同步（无尾部计数）

- 长度计算：`gpuComm::calcGhostSendLen(...)` 仅统计对应维度的 surface 集合大小。
- 打包/通信/解包与 sim 同步相同，但 buffer 不包含尾部计数，长度即为 payload 条目数。

## 3. 数据移动路径对比

### 3.1 CPU 版（典型路径）

- CPU 集合 -> CPU 线性 buffer -> MPI 发送
- MPI 接收 -> CPU 线性 buffer -> （可选）H2D 拷贝/CPU 应用

### 3.2 GPU 版（典型路径）

- GPU 集合（device hash）-> GPU 线性 buffer（device）-> NCCL P2P
- NCCL 接收（device buffer）-> GPU kernel 解包写回（device hash / lattice）
- Host/Device 仅发生“长度 8 字节”的 D2H，用于决定 payload 的 `ncclSend/ncclRecv` 参数与显存扩容策略

## 4. 入口侧流程差异总结

- CPU：`MPI_Barrier` + 2 次通信（sim + ghost），每次通信依赖 `MPI_Probe` 探测长度
- GPU：`gpuComm::barrier` + 2 次通信（sim + ghost），每次通信使用 NCCL 先交换长度再收发 payload，payload 全程驻留 GPU

## 5. 显存分配位置（buffer / surface / ghost）

本节回答“哪些对象在什么地方分配了显存”，并区分“新 NCCL 流程实际使用的”与“旧 CPU→GPU 过渡路径里仍存在但新流程不再依赖的”。

### 5.1 NCCL 新流程使用的通信 buffer（send/recv）

- `d_send_len` / `d_recv_len`（用于 NCCL 先交换长度的 device 标量）：在 [`startTimeLoopGPU`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L24-L52) 内 `hipMalloc` 分配。
- `d_sim_send_buf[]` / `d_sim_recv_buf[]`（Sim 同步 payload）：在 [`startTimeLoopGPU`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L93-L113) 内通过 `gpuComm::ensureBuffer(...)` 触发 `hipMalloc/hipFree` 扩容复用；分配逻辑在 [`gpuComm::ensureBuffer`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip#L190-L214)。
- `d_ghost_send_buf[]` / `d_ghost_recv_buf[]`（Ghost 同步 payload）：同上，调用点在 [`startTimeLoopGPU`](file:///C:/Users/99443/Documents/kmcs/kmc/src/algorithms/sublattice.inl#L126-L146)，分配逻辑同 [`gpuComm::ensureBuffer`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip#L190-L214)。

### 5.2 GPU 侧 surface/ghost 集合（HIPHashSet）

这里指用于“格点/缺陷集合”的 `surface_Hash` 与 `ghost_Hash`（注意：这不是 `exchange_*` 系列）。

- 分配入口：[`gpu_simulate.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpu_simulate.hip#L1255-L1277) 中
  - `surface_Hash = new HIPHashSet(surface_size);`
  - `ghost_Hash = new HIPHashSet(ghost_size);`
- 具体显存分配：`HIPHashSet` 构造函数内部会 `hipMalloc(keys)`、`hipMalloc(d_table)` 并拷贝初始化，见 [`DeviceVacRatesSolver.cpp`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/DeviceVacRatesSolver.cpp#L10-L116)。

### 5.3 g_meta（设备端元数据指针）

- 设备端符号：[`global_var.h`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/global_var.h#L1-L21) 中声明 `__device__ static dev_meta *g_meta;`。
- 分配与赋值：
  - `hipMalloc(&d_meta, sizeof(dev_meta))` + `hipMemcpy(d_meta, &meta, ...)`：[`gpu_simulate.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpu_simulate.hip#L1266-L1279)
  - `setGlobalPointer<<<...>>>(...)` 内将 `g_meta = meta;`：[`gpu_simulate.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpu_simulate.hip#L592-L620)

### 5.4 exchange_surface / exchange_ghost（GPUHashSet，用于本轮通信的“交换集合”）

这里指 `g_exchange_ghost_Hash[]` 与 `g_exchange_surface_{x,y,z}_Hash[]`，它们在通信过程中被“插入/清空/计数/打包”。

- 设备端符号声明（结构体数组本体）：[`global_var.h`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/global_var.h#L15-L21)。
- 使用/清空/计数/插入的位置：
  - 清空 kernel：[`gpuComm.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip#L72-L117)
  - 插入（把 latticeId 写入对应 exchange hash）：[`gpu_simulate.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpu_simulate.hip#L1902-L1949) 与接收 kernel 路径 [`gpuComm.hip`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip#L720-L783)
- “显存分配”现状说明：在当前仓库代码里，仅能确认这些对象作为 `GPUHashSet` 结构体数组被编译到 device 侧，但**未找到**对其内部 `keys` 指针进行 `hipMalloc`、以及对 `capacity/empty_flag/tombstone_flag` 做完整初始化的代码路径（全仓库搜索未命中）。因此如果运行时确实依赖这些 exchange hash，需补齐一段显式初始化/分配逻辑（类似 `HIPHashSet` 的构造流程），否则清空/计数/插入将依赖未定义的 `keys/capacity`。

### 5.5 旧 CPU→GPU 过渡通路里仍存在的 buffer 分配点（新 NCCL 流程不再依赖）

这些函数会分配 pinned host buffer 与 device buffer，并发生 payload 级别 H2D/D2H 拷贝；在新 NCCL 流程下不再推荐走这条链路，但它们解释了你在代码里还能看到的“buffer 显存分配点”。

- [`transferBufferToGPU/transferBufferToGPU2`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpu_simulate.hip#L1833-L1893)：`hipHostMalloc` + `hipMalloc` + `hipMemcpy`。
- [`onReceive2_surface_gpu`](file:///C:/Users/99443/Documents/kmcs/kmc/gpu/gpuComm.hip#L785-L845)：`d_Send_Regions` 的 `hipMalloc/hipMemcpy`，以及接收缓冲区的 `hipHostMalloc/hipMalloc/hipMemcpy`。
