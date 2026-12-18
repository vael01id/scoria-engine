#ifndef SCORIA_VK_H
#define SCORIA_VK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Hard limits tuned for AMD Radeon 680M (RDNA 2, maxBufferSize = 2.00 GiB) */
#define SC_VK_MAX_SLAB_BYTES        (1792ULL * 1024ULL * 1024ULL) /* 1.75 GiB < 2.00 GiB */
#define SC_VK_GLOBAL_CEILING_BYTES  10000000000ULL                /* 10.0 GB hard ceiling */
#define SC_VK_MAX_HEAPS             VK_MAX_MEMORY_HEAPS
#define SC_VK_MAX_PUSH_BYTES        256U

typedef enum {
    SC_VK_MEM_DEVICE_LOCAL = 0, /* heap[0] type[0]: DEVICE_LOCAL */
    SC_VK_MEM_HOST_WC      = 1, /* heap[1] type[1]: HOST_VISIBLE|COHERENT (WC) */
    SC_VK_MEM_HOST_CACHED  = 2, /* heap[1] type[3]: HOST_VISIBLE|COHERENT|CACHED */
    SC_VK_MEM_BAR          = 3, /* heap[2] type[2]: DEVICE_LOCAL|HOST_VISIBLE|COHERENT */
    SC_VK_MEM_EXT_HOST     = 4, /* VK_EXT_external_memory_host (4KB VirtualAlloc) */
    SC_VK_MEM_KIND_COUNT   = 5
} sc_vk_mem_kind_t;

typedef struct {
    uint32_t heap_count;
    uint64_t heap_size[SC_VK_MAX_HEAPS];
    uint64_t heap_budget[SC_VK_MAX_HEAPS];
    uint64_t heap_usage[SC_VK_MAX_HEAPS];
    uint64_t heap_limit[SC_VK_MAX_HEAPS];     /* dynamic <= 90% budget clamp */
    uint64_t heap_allocated[SC_VK_MAX_HEAPS]; /* tracked by scoria allocator */
    uint32_t heap_flags[SC_VK_MAX_HEAPS];

    uint64_t sys_ram_total;
    uint64_t sys_ram_avail;
    uint64_t total_allocated_bytes;           /* Vulkan slabs + ext_host */
    uint64_t global_ceiling_bytes;            /* <= 10.0 GB */
} sc_vk_mem_status_t;

typedef struct {
    VkBuffer         buffer;
    VkDeviceMemory   memory;
    VkDeviceAddress  bda;
    void            *mapped;           /* non-NULL when host-visible or imported host */
    uint64_t         size;             /* requested usable size */
    uint64_t         alloc_size;       /* actual VkDeviceMemory allocation size */
    uint64_t         bump_off;         /* optional sub-allocator cursor */
    sc_vk_mem_kind_t kind;
    uint32_t         mem_type_index;
    uint32_t         heap_index;
    bool             owns_host_alloc;  /* true if allocated via VirtualAlloc for EXT_HOST */
} sc_vk_slab_t;

typedef struct {
    VkPipeline       pipeline;
    VkPipelineLayout layout;
    uint32_t         push_size;
    uint32_t         subgroup_size;
} sc_vk_pipeline_t;

typedef struct {
    bool     enable_validation;
    bool     prefer_integrated;        /* true: prefer Radeon 680M / integrated RDNA2 */
    uint64_t global_ceiling_bytes;     /* 0 -> SC_VK_GLOBAL_CEILING_BYTES (10.0 GB) */
    uint32_t heap_budget_pct;          /* 0 -> 90 (clamp <= 90% heap budget) */
} sc_vk_config_t;

typedef struct {
    VkInstance               instance;
    VkDebugUtilsMessengerEXT debug_messenger;
    VkPhysicalDevice         phys_dev;
    VkDevice                 device;

    /* Queues: dedicated compute + dedicated async transfer (queueFamily[1] on 680M) */
    uint32_t                 queue_family;
    uint32_t                 compute_queue_idx;
    uint32_t                 transfer_queue_idx;
    VkQueue                  compute_queue;
    VkQueue                  transfer_queue;
    VkCommandPool            compute_pool;
    VkCommandPool            transfer_pool;

    /* Probed hardware properties & capabilities */
    char                     device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint32_t                 api_version;
    uint32_t                 driver_version;
    uint32_t                 vendor_id;
    uint32_t                 device_id;
    float                    timestamp_period_ns;
    uint64_t                 max_buffer_size;
    uint64_t                 max_alloc_size;
    uint32_t                 max_push_const_size;
    uint32_t                 max_shared_mem_size;
    uint32_t                 min_subgroup_size;
    uint32_t                 max_subgroup_size;
    uint64_t                 ext_host_align;

    bool                     has_validation;
    bool                     has_memory_budget;
    bool                     has_ext_memory_host;
    bool                     has_push_descriptor;
    bool                     has_dot_4x8_signed;
    bool                     has_subgroup_control;
    bool                     has_full_subgroups;
    bool                     has_fp16;
    bool                     has_int8;

    /* Memory topology & live accounting */
    VkPhysicalDeviceMemoryProperties mem_props;
    int32_t                  mem_type_idx[SC_VK_MEM_KIND_COUNT]; /* -1 if unavailable */
    uint32_t                 heap_budget_pct;
    uint64_t                 global_ceiling_bytes;
    uint64_t                 heap_limit[SC_VK_MAX_HEAPS];
    uint64_t                 heap_allocated[SC_VK_MAX_HEAPS];
    uint64_t                 ext_host_allocated;
    uint64_t                 total_allocated_bytes;

    /* Validation diagnostics */
    volatile uint32_t        validation_errors;
    volatile uint32_t        validation_warnings;

    /* Extension device function pointers */
    PFN_vkGetMemoryHostPointerPropertiesEXT pfn_get_host_ptr_props;
    PFN_vkCmdPushDescriptorSetKHR           pfn_cmd_push_desc;
} sc_vk_ctx_t;

/* Lifecycle */
bool sc_vk_init(sc_vk_ctx_t *ctx, const sc_vk_config_t *cfg);
void sc_vk_destroy(sc_vk_ctx_t *ctx);

/* Memory status & budget queries */
bool sc_vk_query_mem_status(sc_vk_ctx_t *ctx, sc_vk_mem_status_t *out);
const char *sc_vk_mem_kind_name(sc_vk_mem_kind_t kind);

/* <= 1.75 GiB BDA Slab Allocator */
bool sc_vk_slab_alloc(
    sc_vk_ctx_t       *ctx,
    uint64_t           size_bytes,
    sc_vk_mem_kind_t   kind,
    VkBufferUsageFlags extra_usage,
    sc_vk_slab_t      *out_slab
);

bool sc_vk_slab_import_host(
    sc_vk_ctx_t       *ctx,
    void              *host_ptr,
    uint64_t           size_bytes,
    VkBufferUsageFlags extra_usage,
    bool               owns_virtual_alloc,
    sc_vk_slab_t      *out_slab
);

bool sc_vk_slab_suballoc(
    sc_vk_slab_t    *slab,
    uint64_t         bytes,
    uint64_t         align,
    uint64_t        *out_off,
    VkDeviceAddress *out_bda,
    void           **out_mapped
);

void sc_vk_slab_reset_bump(sc_vk_slab_t *slab);
void sc_vk_slab_free(sc_vk_ctx_t *ctx, sc_vk_slab_t *slab);

/* Timeline semaphores */
bool sc_vk_timeline_create(sc_vk_ctx_t *ctx, uint64_t initial_val, VkSemaphore *out_sem);
bool sc_vk_timeline_wait(sc_vk_ctx_t *ctx, VkSemaphore sem, uint64_t value, uint64_t timeout_ns);
bool sc_vk_timeline_value(sc_vk_ctx_t *ctx, VkSemaphore sem, uint64_t *out_val);
void sc_vk_timeline_destroy(sc_vk_ctx_t *ctx, VkSemaphore sem);

/* Compute pipeline loader (BDA push-constant layout + Wave32/64 full subgroup control) */
bool sc_vk_pipeline_create_spv(
    sc_vk_ctx_t                *ctx,
    const uint32_t             *spv_words,
    size_t                      spv_bytes,
    uint32_t                    push_const_size,
    uint32_t                    subgroup_size, /* 0=default, 32=Wave32, 64=Wave64 */
    const VkSpecializationInfo *spec_info,
    sc_vk_pipeline_t           *out_pipe
);

bool sc_vk_pipeline_create_file(
    sc_vk_ctx_t                *ctx,
    const char                 *spv_path,
    uint32_t                    push_const_size,
    uint32_t                    subgroup_size,
    const VkSpecializationInfo *spec_info,
    sc_vk_pipeline_t           *out_pipe
);

void sc_vk_pipeline_destroy(sc_vk_ctx_t *ctx, sc_vk_pipeline_t *pipe);

/* Command buffer & synchronization2 helpers */
bool sc_vk_cmd_alloc_one(sc_vk_ctx_t *ctx, bool transfer_queue, VkCommandBuffer *out_cmd);
void sc_vk_cmd_free_one(sc_vk_ctx_t *ctx, bool transfer_queue, VkCommandBuffer cmd);

bool sc_vk_cmd_begin_one_time(VkCommandBuffer cmd);
bool sc_vk_cmd_begin_secondary_reuse(VkCommandBuffer cmd);
void sc_vk_cmd_barrier_compute(VkCommandBuffer cmd);
void sc_vk_cmd_barrier_compute_to_indirect(VkCommandBuffer cmd);
void sc_vk_cmd_barrier_transfer_to_compute(VkCommandBuffer cmd);
void sc_vk_cmd_barrier_compute_to_transfer(VkCommandBuffer cmd);
void sc_vk_cmd_dispatch(
    VkCommandBuffer         cmd,
    const sc_vk_pipeline_t *pipe,
    const void             *push_data,
    uint32_t                gx,
    uint32_t                gy,
    uint32_t                gz
);
void sc_vk_cmd_dispatch_indirect(
    VkCommandBuffer         cmd,
    const sc_vk_pipeline_t *pipe,
    const void             *push_data,
    VkBuffer                indirect_buf,
    VkDeviceSize            indirect_off
);

bool sc_vk_submit_sync(sc_vk_ctx_t *ctx, bool use_transfer_queue, VkCommandBuffer cmd);
bool sc_vk_submit_timeline(
    sc_vk_ctx_t    *ctx,
    bool            use_transfer_queue,
    VkCommandBuffer cmd,
    VkSemaphore     wait_sem,
    uint64_t        wait_val,
    VkSemaphore     signal_sem,
    uint64_t        signal_val
);

/* Host/GPU convenience staging copy (via transfer queue) */
bool sc_vk_copy_buffer_sync(
    sc_vk_ctx_t *ctx,
    VkBuffer     src,
    uint64_t     src_off,
    VkBuffer     dst,
    uint64_t     dst_off,
    uint64_t     size_bytes
);

/* GPU timestamp query helper (2 timestamps: start & end -> elapsed nanoseconds) */
bool sc_vk_ts_pool_create(sc_vk_ctx_t *ctx, uint32_t count, VkQueryPool *out_pool);
void sc_vk_ts_pool_destroy(sc_vk_ctx_t *ctx, VkQueryPool pool);
bool sc_vk_ts_elapsed_ns(sc_vk_ctx_t *ctx, VkQueryPool pool, uint32_t q_start, uint32_t q_end, double *out_ns);

#ifdef __cplusplus
}
#endif

#endif /* SCORIA_VK_H */
