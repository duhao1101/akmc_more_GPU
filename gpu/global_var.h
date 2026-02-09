#define debug_gpu true
__device__ static GPUHashSet *g_MoRe_Hash;
__device__ static GPUHashSet *g_MoMo_Hash;
__device__ static GPUHashSet *g_Re_Hash;
__device__ static GPUHashSet *g_V_Hash;
__device__ static dev_meta *g_meta;
__device__ static GPUHashSet *g_Busy_Set;
__device__ static GPUHashSet *g_surface_Hash;
__device__ static GPUHashSet *g_ghost_Hash; 
//这个是一维的,上面的这个只是缓冲数据而不是真正的ghost/surface区存储
__device__ static long int  *g_Pair_Atoms;
//这个是多维的数组
__device__ static GPUHashSet **g_exchange_ghost_Hash;
__device__ static GPUHashSet **g_exchange_surface_x_Hash;
__device__ static GPUHashSet **g_exchange_surface_y_Hash;
__device__ static GPUHashSet **g_exchange_surface_z_Hash;

static long int g_exchange_ghost_size;
static long int g_exchange_surface_size;

static int exchange_ghost_session_size = 7;
static int exchange_surface_session_size = 8;


static long int arr_size;
static long int pair_atoms_size;
