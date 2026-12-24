#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "scoria_vk.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

static VKAPI_ATTR VkBool32 VKAPI_CALL sc_vk_debug_cb(
    VkDebugUtilsMessageSeverityFlagBitsEXT      severity,
    VkDebugUtilsMessageTypeFlagsEXT             types,
    const VkDebugUtilsMessengerCallbackDataEXT *data,
    void                                       *user_data
) {
    (void)types;
    sc_vk_ctx_t *ctx = (sc_vk_ctx_t *)user_data;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (ctx) InterlockedIncrement((volatile LONG *)&ctx->validation_errors);
        fprintf(stderr, "[VK-ERR] %s\n", data && data->pMessage ? data->pMessage : "(null)");
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        if (ctx) InterlockedIncrement((volatile LONG *)&ctx->validation_warnings);
        fprintf(stderr, "[VK-WARN] %s\n", data && data->pMessage ? data->pMessage : "(null)");
    }
    return VK_FALSE;
}

static bool sc_has_layer(const VkLayerProperties *layers, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(layers[i].layerName, name) == 0) return true;
    }
    return false;
}

static bool sc_has_ext(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; ++i) {
        if (strcmp(exts[i].extensionName, name) == 0) return true;
    }
    return false;
}

static int32_t sc_find_mem_type(
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t                                type_bits,
    VkMemoryPropertyFlags                   required,
    VkMemoryPropertyFlags                   forbidden
) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if (!(type_bits & (1U << i))) continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & required) == required && (f & forbidden) == 0) {
            return (int32_t)i;
        }
    }
    return -1;
}

const char *sc_vk_mem_kind_name(sc_vk_mem_kind_t kind) {
    switch (kind) {
        case SC_VK_MEM_DEVICE_LOCAL: return "heap[0] DEVICE_LOCAL";
        case SC_VK_MEM_HOST_WC:      return "heap[1] HOST_WC";
        case SC_VK_MEM_HOST_CACHED:  return "heap[1] HOST_CACHED";
        case SC_VK_MEM_BAR:          return "heap[2] BAR";
        case SC_VK_MEM_EXT_HOST:     return "EXT_MEMORY_HOST";
        default:                     return "UNKNOWN";
    }
}

bool sc_vk_query_mem_status(sc_vk_ctx_t *ctx, sc_vk_mem_status_t *out) {
    if (!ctx || !out || !ctx->phys_dev) return false;
    memset(out, 0, sizeof(*out));

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT
    };
    VkPhysicalDeviceMemoryProperties2 mp2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = ctx->has_memory_budget ? &budget : NULL
    };
    vkGetPhysicalDeviceMemoryProperties2(ctx->phys_dev, &mp2);

    out->heap_count = mp2.memoryProperties.memoryHeapCount;
    for (uint32_t h = 0; h < out->heap_count && h < SC_VK_MAX_HEAPS; ++h) {
        uint64_t sz = mp2.memoryProperties.memoryHeaps[h].size;
        uint64_t b  = ctx->has_memory_budget ? budget.heapBudget[h] : sz;
        uint64_t u  = ctx->has_memory_budget ? budget.heapUsage[h]  : ctx->heap_allocated[h];
        out->heap_size[h]      = sz;
        out->heap_budget[h]    = b;
        out->heap_usage[h]     = u;
        out->heap_limit[h]     = (b * (uint64_t)ctx->heap_budget_pct) / 100ULL;
        out->heap_allocated[h] = ctx->heap_allocated[h];
        out->heap_flags[h]     = mp2.memoryProperties.memoryHeaps[h].flags;
    }

    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out->sys_ram_total = (uint64_t)ms.ullTotalPhys;
        out->sys_ram_avail = (uint64_t)ms.ullAvailPhys;
    }
    out->total_allocated_bytes = ctx->total_allocated_bytes;
    out->global_ceiling_bytes  = ctx->global_ceiling_bytes;
    return true;
}

static uint32_t sc_pick_compute_queue_family(VkPhysicalDevice pd, uint32_t *out_queue_count) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
    VkQueueFamilyProperties props[16];
    if (count > 16) count = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, props);

    uint32_t dedicated = UINT32_MAX;
    uint32_t fallback  = UINT32_MAX;
    for (uint32_t i = 0; i < count; ++i) {
        VkQueueFlags f = props[i].queueFlags;
        bool has_comp = (f & VK_QUEUE_COMPUTE_BIT) != 0;
        bool has_xfer = (f & VK_QUEUE_TRANSFER_BIT) != 0;
        bool has_gfx  = (f & VK_QUEUE_GRAPHICS_BIT) != 0;
        if (has_comp && has_xfer && !has_gfx && dedicated == UINT32_MAX) {
            dedicated = i;
        }
        if (has_comp && fallback == UINT32_MAX) {
            fallback = i;
        }
    }
    uint32_t chosen = (dedicated != UINT32_MAX) ? dedicated : fallback;
    if (chosen != UINT32_MAX && out_queue_count) {
        *out_queue_count = props[chosen].queueCount;
    }
    return chosen;
}

bool sc_vk_init(sc_vk_ctx_t *ctx, const sc_vk_config_t *cfg) {
    if (!ctx) return false;
    memset(ctx, 0, sizeof(*ctx));
    for (int i = 0; i < SC_VK_MEM_KIND_COUNT; ++i) ctx->mem_type_idx[i] = -1;

    sc_vk_config_t def = {
        .enable_validation    = false,
        .prefer_integrated    = true,
        .global_ceiling_bytes = SC_VK_GLOBAL_CEILING_BYTES,
        .heap_budget_pct      = 90U
    };
    if (cfg) {
        def.enable_validation    = cfg->enable_validation;
        def.prefer_integrated    = cfg->prefer_integrated;
        if (cfg->global_ceiling_bytes > 0) def.global_ceiling_bytes = cfg->global_ceiling_bytes;
        if (cfg->heap_budget_pct > 0 && cfg->heap_budget_pct <= 95U) def.heap_budget_pct = cfg->heap_budget_pct;
    }
    ctx->global_ceiling_bytes = def.global_ceiling_bytes;
    ctx->heap_budget_pct      = def.heap_budget_pct;

    /* 1. Instance + optional VK_LAYER_KHRONOS_validation */
    const char *inst_layers[1];
    uint32_t    n_inst_layers = 0;
    const char *inst_exts[2];
    uint32_t    n_inst_exts = 0;

    if (def.enable_validation) {
        uint32_t lcnt = 0;
        vkEnumerateInstanceLayerProperties(&lcnt, NULL);
        VkLayerProperties *lprops = lcnt ? (VkLayerProperties *)malloc(lcnt * sizeof(*lprops)) : NULL;
        if (lprops) {
            vkEnumerateInstanceLayerProperties(&lcnt, lprops);
            if (sc_has_layer(lprops, lcnt, "VK_LAYER_KHRONOS_validation")) {
                inst_layers[n_inst_layers++] = "VK_LAYER_KHRONOS_validation";
                ctx->has_validation = true;
            } else {
                fprintf(stderr, "[vk_core] WARNING: VK_LAYER_KHRONOS_validation not found!\n");
            }
            free(lprops);
        }

        uint32_t ecnt = 0;
        vkEnumerateInstanceExtensionProperties(NULL, &ecnt, NULL);
        VkExtensionProperties *eprops = ecnt ? (VkExtensionProperties *)malloc(ecnt * sizeof(*eprops)) : NULL;
        if (eprops) {
            vkEnumerateInstanceExtensionProperties(NULL, &ecnt, eprops);
            if (ctx->has_validation && sc_has_ext(eprops, ecnt, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
                inst_exts[n_inst_exts++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
            }
            free(eprops);
        }
    }

    VkApplicationInfo app_info = {
        .sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName   = "scoria",
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName        = "scoria-vk",
        .engineVersion      = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion         = VK_API_VERSION_1_3
    };

    VkDebugUtilsMessengerCreateInfoEXT dbg_ci = {
        .sType           = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT,
        .messageType     = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
        .pfnUserCallback = sc_vk_debug_cb,
        .pUserData       = ctx
    };

    VkInstanceCreateInfo inst_ci = {
        .sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext                   = (ctx->has_validation && n_inst_exts > 0) ? &dbg_ci : NULL,
        .pApplicationInfo        = &app_info,
        .enabledLayerCount       = n_inst_layers,
        .ppEnabledLayerNames     = inst_layers,
        .enabledExtensionCount   = n_inst_exts,
        .ppEnabledExtensionNames = inst_exts
    };

    VkResult vr = vkCreateInstance(&inst_ci, NULL, &ctx->instance);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[vk_core] vkCreateInstance failed: %d\n", (int)vr);
        return false;
    }

    if (ctx->has_validation && n_inst_exts > 0) {
        PFN_vkCreateDebugUtilsMessengerEXT pfn_create =
            (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(ctx->instance, "vkCreateDebugUtilsMessengerEXT");
        if (pfn_create) {
            pfn_create(ctx->instance, &dbg_ci, NULL, &ctx->debug_messenger);
        }
    }

    /* 2. Select physical device (prefer Radeon 680M / AMD integrated GPU with Vulkan 1.3+) */
    uint32_t dev_cnt = 0;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_cnt, NULL);
    if (dev_cnt == 0) {
        fprintf(stderr, "[vk_core] No Vulkan physical devices found\n");
        sc_vk_destroy(ctx);
        return false;
    }
    VkPhysicalDevice devs[16];
    if (dev_cnt > 16) dev_cnt = 16;
    vkEnumeratePhysicalDevices(ctx->instance, &dev_cnt, devs);

    int best_score = -1;
    for (uint32_t i = 0; i < dev_cnt; ++i) {
        VkPhysicalDeviceProperties dp;
        vkGetPhysicalDeviceProperties(devs[i], &dp);
        if (dp.apiVersion < VK_API_VERSION_1_3) continue;
        int score = 10;
        if (strstr(dp.deviceName, "680M") != NULL) score += 1000;
        if (dp.vendorID == 0x1002U) score += 100; /* AMD */
        if (def.prefer_integrated && dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 50;
        if (!def.prefer_integrated && dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 50;
        if (score > best_score) {
            best_score    = score;
            ctx->phys_dev = devs[i];
        }
    }
    if (!ctx->phys_dev) {
        fprintf(stderr, "[vk_core] No Vulkan 1.3+ physical device found\n");
        sc_vk_destroy(ctx);
        return false;
    }

    /* 3. Query device extensions, properties & Vulkan 1.1/1.2/1.3 features */
    uint32_t dext_cnt = 0;
    vkEnumerateDeviceExtensionProperties(ctx->phys_dev, NULL, &dext_cnt, NULL);
    VkExtensionProperties *dexts = dext_cnt ? (VkExtensionProperties *)malloc(dext_cnt * sizeof(*dexts)) : NULL;
    if (dexts) vkEnumerateDeviceExtensionProperties(ctx->phys_dev, NULL, &dext_cnt, dexts);

    ctx->has_memory_budget   = dexts && sc_has_ext(dexts, dext_cnt, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    ctx->has_ext_memory_host = dexts && sc_has_ext(dexts, dext_cnt, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    ctx->has_push_descriptor = dexts && sc_has_ext(dexts, dext_cnt, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    free(dexts);

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host_props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT
    };
    VkPhysicalDeviceVulkan13Properties props13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
        .pNext = ctx->has_ext_memory_host ? &ext_host_props : NULL
    };
    VkPhysicalDeviceVulkan11Properties props11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
        .pNext = &props13
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &props11
    };
    vkGetPhysicalDeviceProperties2(ctx->phys_dev, &props2);

    memcpy(ctx->device_name, props2.properties.deviceName, sizeof(ctx->device_name));
    ctx->api_version         = props2.properties.apiVersion;
    ctx->driver_version      = props2.properties.driverVersion;
    ctx->vendor_id           = props2.properties.vendorID;
    ctx->device_id           = props2.properties.deviceID;
    ctx->timestamp_period_ns = props2.properties.limits.timestampPeriod;
    ctx->max_alloc_size      = props11.maxMemoryAllocationSize;
    ctx->max_buffer_size     = props13.maxBufferSize ? props13.maxBufferSize : props11.maxMemoryAllocationSize;
    ctx->max_push_const_size = props2.properties.limits.maxPushConstantsSize;
    ctx->max_shared_mem_size = props2.properties.limits.maxComputeSharedMemorySize;
    ctx->min_subgroup_size   = props13.minSubgroupSize;
    ctx->max_subgroup_size   = props13.maxSubgroupSize;
    ctx->ext_host_align      = ctx->has_ext_memory_host ? ext_host_props.minImportedHostPointerAlignment : 0;
    ctx->has_dot_4x8_signed  = props13.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE;

    VkPhysicalDeviceVulkan13Features feat13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features feat12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &feat13 };
    VkPhysicalDeviceVulkan11Features feat11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &feat12 };
    VkPhysicalDeviceFeatures2        feat2  = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &feat11 };
    vkGetPhysicalDeviceFeatures2(ctx->phys_dev, &feat2);

    if (!feat12.bufferDeviceAddress || !feat12.timelineSemaphore || !feat12.scalarBlockLayout || !feat13.synchronization2) {
        fprintf(stderr, "[vk_core] Missing mandatory Vulkan 1.2/1.3 features (BDA/timeline/scalar/sync2)\n");
        sc_vk_destroy(ctx);
        return false;
    }

    ctx->has_subgroup_control = feat13.subgroupSizeControl == VK_TRUE &&
                                (props13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
    ctx->has_full_subgroups   = feat13.computeFullSubgroups == VK_TRUE;
    ctx->has_fp16             = feat12.shaderFloat16 == VK_TRUE && feat11.storageBuffer16BitAccess == VK_TRUE;
    ctx->has_int8             = feat12.shaderInt8 == VK_TRUE && feat12.storageBuffer8BitAccess == VK_TRUE;

    /* 4. Create logical device with compute queue 0 + async transfer queue 1 */
    uint32_t qcount = 0;
    ctx->queue_family = sc_pick_compute_queue_family(ctx->phys_dev, &qcount);
    if (ctx->queue_family == UINT32_MAX) {
        fprintf(stderr, "[vk_core] No compute queue family found\n");
        sc_vk_destroy(ctx);
        return false;
    }
    const char *no_xfer_env = getenv("SC_NO_XFER_QUEUE");
    const bool amd_uma      = (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) &&
                              (ctx->vendor_id == 0x1002U);
    const bool single_queue = (no_xfer_env && no_xfer_env[0] != '\0')
                              ? (no_xfer_env[0] == '1')
                              : amd_uma;
    uint32_t use_queues     = (!single_queue && qcount >= 2U) ? 2U : 1U;
    ctx->compute_queue_idx  = 0U;
    ctx->transfer_queue_idx = (use_queues >= 2U) ? 1U : 0U;

    float q_priorities[2] = { 1.0f, 0.8f };
    VkDeviceQueueCreateInfo q_ci = {
        .sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->queue_family,
        .queueCount       = use_queues,
        .pQueuePriorities = q_priorities
    };

    VkPhysicalDeviceVulkan13Features en13 = {
        .sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .synchronization2         = VK_TRUE,
        .maintenance4             = feat13.maintenance4,
        .shaderIntegerDotProduct  = feat13.shaderIntegerDotProduct,
        .subgroupSizeControl      = feat13.subgroupSizeControl,
        .computeFullSubgroups     = feat13.computeFullSubgroups
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType                             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext                             = &en13,
        .storageBuffer8BitAccess           = feat12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = feat12.uniformAndStorageBuffer8BitAccess,
        .shaderFloat16                     = feat12.shaderFloat16,
        .shaderInt8                        = feat12.shaderInt8,
        .scalarBlockLayout                 = VK_TRUE,
        .timelineSemaphore                 = VK_TRUE,
        .bufferDeviceAddress               = VK_TRUE,
        .vulkanMemoryModel                 = feat12.vulkanMemoryModel,
        .vulkanMemoryModelDeviceScope      = feat12.vulkanMemoryModelDeviceScope
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType                              = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext                              = &en12,
        .storageBuffer16BitAccess           = feat11.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = feat11.uniformAndStorageBuffer16BitAccess
    };
    VkPhysicalDeviceFeatures2 en2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &en11,
        .features = {
            .shaderInt16 = feat2.features.shaderInt16,
            .shaderInt64 = feat2.features.shaderInt64
        }
    };

    const char *en_exts[4];
    uint32_t    n_en_exts = 0;
    if (ctx->has_memory_budget)   en_exts[n_en_exts++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    if (ctx->has_ext_memory_host) en_exts[n_en_exts++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    if (ctx->has_push_descriptor) en_exts[n_en_exts++] = VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME;

    VkDeviceCreateInfo dev_ci = {
        .sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext                   = &en2,
        .queueCreateInfoCount    = 1,
        .pQueueCreateInfos       = &q_ci,
        .enabledExtensionCount   = n_en_exts,
        .ppEnabledExtensionNames = en_exts
    };

    vr = vkCreateDevice(ctx->phys_dev, &dev_ci, NULL, &ctx->device);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[vk_core] vkCreateDevice failed: %d\n", (int)vr);
        sc_vk_destroy(ctx);
        return false;
    }

    vkGetDeviceQueue(ctx->device, ctx->queue_family, ctx->compute_queue_idx, &ctx->compute_queue);
    vkGetDeviceQueue(ctx->device, ctx->queue_family, ctx->transfer_queue_idx, &ctx->transfer_queue);

    if (ctx->has_ext_memory_host) {
        ctx->pfn_get_host_ptr_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
            vkGetDeviceProcAddr(ctx->device, "vkGetMemoryHostPointerPropertiesEXT");
    }
    if (ctx->has_push_descriptor) {
        ctx->pfn_cmd_push_desc = (PFN_vkCmdPushDescriptorSetKHR)
            vkGetDeviceProcAddr(ctx->device, "vkCmdPushDescriptorSetKHR");
    }

    VkCommandPoolCreateInfo pool_ci = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->queue_family
    };
    if (vkCreateCommandPool(ctx->device, &pool_ci, NULL, &ctx->compute_pool) != VK_SUCCESS ||
        vkCreateCommandPool(ctx->device, &pool_ci, NULL, &ctx->transfer_pool) != VK_SUCCESS) {
        fprintf(stderr, "[vk_core] vkCreateCommandPool failed\n");
        sc_vk_destroy(ctx);
        return false;
    }

    /* 5. Probe memory heaps/types and lock initial per-heap <= 90% budget clamps */
    vkGetPhysicalDeviceMemoryProperties(ctx->phys_dev, &ctx->mem_props);
    const uint32_t all_bits = ~0U;
    ctx->mem_type_idx[SC_VK_MEM_DEVICE_LOCAL] = sc_find_mem_type(
        &ctx->mem_props, all_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    ctx->mem_type_idx[SC_VK_MEM_HOST_WC] = sc_find_mem_type(
        &ctx->mem_props, all_bits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    ctx->mem_type_idx[SC_VK_MEM_HOST_CACHED] = sc_find_mem_type(
        &ctx->mem_props, all_bits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ctx->mem_type_idx[SC_VK_MEM_BAR] = sc_find_mem_type(
        &ctx->mem_props, all_bits,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0);

    sc_vk_mem_status_t st;
    if (sc_vk_query_mem_status(ctx, &st)) {
        for (uint32_t h = 0; h < st.heap_count && h < SC_VK_MAX_HEAPS; ++h) {
            ctx->heap_limit[h] = st.heap_limit[h];
        }
    }
    return true;
}

void sc_vk_destroy(sc_vk_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->device) {
        vkDeviceWaitIdle(ctx->device);
        if (ctx->compute_pool)  vkDestroyCommandPool(ctx->device, ctx->compute_pool, NULL);
        if (ctx->transfer_pool) vkDestroyCommandPool(ctx->device, ctx->transfer_pool, NULL);
        vkDestroyDevice(ctx->device, NULL);
    }
    if (ctx->instance) {
        if (ctx->debug_messenger) {
            PFN_vkDestroyDebugUtilsMessengerEXT pfn_destroy =
                (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(ctx->instance, "vkDestroyDebugUtilsMessengerEXT");
            if (pfn_destroy) pfn_destroy(ctx->instance, ctx->debug_messenger, NULL);
        }
        vkDestroyInstance(ctx->instance, NULL);
    }
    memset(ctx, 0, sizeof(*ctx));
}

bool sc_vk_slab_import_host(
    sc_vk_ctx_t       *ctx,
    void              *host_ptr,
    uint64_t           size_bytes,
    VkBufferUsageFlags extra_usage,
    bool               owns_virtual_alloc,
    sc_vk_slab_t      *out_slab
) {
    if (!ctx || !out_slab || !host_ptr || size_bytes == 0) return false;
    memset(out_slab, 0, sizeof(*out_slab));
    if (!ctx->has_ext_memory_host || !ctx->pfn_get_host_ptr_props) return false;

    uint64_t align = ctx->ext_host_align ? ctx->ext_host_align : 4096ULL;
    if (((uintptr_t)host_ptr & (align - 1ULL)) != 0 || (size_bytes & (align - 1ULL)) != 0) {
        fprintf(stderr, "[vk_core] ext_host ptr/size not aligned to %llu B\n", (unsigned long long)align);
        return false;
    }
    if (size_bytes > SC_VK_MAX_SLAB_BYTES || size_bytes > ctx->max_buffer_size) {
        fprintf(stderr, "[vk_core] ext_host size %llu exceeds slab limit\n", (unsigned long long)size_bytes);
        return false;
    }
    if (ctx->total_allocated_bytes + size_bytes > ctx->global_ceiling_bytes) {
        fprintf(stderr, "[vk_core] ext_host alloc exceeds global ceiling\n");
        return false;
    }

    VkExternalMemoryBufferCreateInfo ext_buf_ci = {
        .sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
    };
    VkBufferCreateInfo buf_ci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext       = &ext_buf_ci,
        .size        = size_bytes,
        .usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       extra_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    VkBuffer buf = VK_NULL_HANDLE;
    VkResult vr = vkCreateBuffer(ctx->device, &buf_ci, NULL, &buf);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[vk_core] ext_host vkCreateBuffer failed: %d\n", (int)vr);
        return false;
    }

    VkMemoryRequirements mem_req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &mem_req);
    if (mem_req.size > size_bytes) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] ext_host mem_req.size (%llu) > buffer size (%llu)\n",
                (unsigned long long)mem_req.size, (unsigned long long)size_bytes);
        return false;
    }

    VkMemoryHostPointerPropertiesEXT host_props = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT
    };
    vr = ctx->pfn_get_host_ptr_props(
        ctx->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &host_props);
    if (vr != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] vkGetMemoryHostPointerPropertiesEXT failed: %d\n", (int)vr);
        return false;
    }

    uint32_t valid_bits = mem_req.memoryTypeBits & host_props.memoryTypeBits;
    int32_t  mt = sc_find_mem_type(&ctx->mem_props, valid_bits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mt < 0) mt = sc_find_mem_type(&ctx->mem_props, valid_bits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    if (mt < 0) mt = sc_find_mem_type(&ctx->mem_props, valid_bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
    if (mt < 0) mt = sc_find_mem_type(&ctx->mem_props, valid_bits, 0, 0);
    if (mt < 0) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] ext_host no compatible memoryTypeBits (req=0x%x host=0x%x)\n",
                mem_req.memoryTypeBits, host_props.memoryTypeBits);
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
    };
    VkImportMemoryHostPointerInfoEXT import_info = {
        .sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .pNext        = &flags_info,
        .handleType   = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = host_ptr
    };
    VkMemoryAllocateInfo alloc_info = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext           = &import_info,
        .allocationSize  = size_bytes,
        .memoryTypeIndex = (uint32_t)mt
    };

    VkDeviceMemory mem = VK_NULL_HANDLE;
    vr = vkAllocateMemory(ctx->device, &alloc_info, NULL, &mem);
    if (vr != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] ext_host vkAllocateMemory failed: %d\n", (int)vr);
        return false;
    }

    vr = vkBindBufferMemory(ctx->device, buf, mem, 0);
    if (vr != VK_SUCCESS) {
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] ext_host vkBindBufferMemory failed: %d\n", (int)vr);
        return false;
    }

    VkBufferDeviceAddressInfo bda_info = {
        .sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf
    };
    VkDeviceAddress bda = vkGetBufferDeviceAddress(ctx->device, &bda_info);
    if (bda == 0) {
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] ext_host vkGetBufferDeviceAddress returned 0\n");
        return false;
    }

    uint32_t heap_idx = ctx->mem_props.memoryTypes[mt].heapIndex;
    ctx->ext_host_allocated    += size_bytes;
    ctx->total_allocated_bytes += size_bytes;

    out_slab->buffer          = buf;
    out_slab->memory          = mem;
    out_slab->bda             = bda;
    out_slab->mapped          = host_ptr;
    out_slab->size            = size_bytes;
    out_slab->alloc_size      = size_bytes;
    out_slab->bump_off        = 0;
    out_slab->kind            = SC_VK_MEM_EXT_HOST;
    out_slab->mem_type_index  = (uint32_t)mt;
    out_slab->heap_index      = heap_idx;
    out_slab->owns_host_alloc = owns_virtual_alloc;
    return true;
}

bool sc_vk_slab_alloc(
    sc_vk_ctx_t       *ctx,
    uint64_t           size_bytes,
    sc_vk_mem_kind_t   kind,
    VkBufferUsageFlags extra_usage,
    sc_vk_slab_t      *out_slab
) {
    if (!ctx || !out_slab || size_bytes == 0 || kind >= SC_VK_MEM_KIND_COUNT) return false;
    memset(out_slab, 0, sizeof(*out_slab));

    if (size_bytes > SC_VK_MAX_SLAB_BYTES || size_bytes > ctx->max_buffer_size || size_bytes > ctx->max_alloc_size) {
        fprintf(stderr, "[vk_core] slab size %llu exceeds max slab limit (%llu)\n",
                (unsigned long long)size_bytes, (unsigned long long)SC_VK_MAX_SLAB_BYTES);
        return false;
    }

    if (kind == SC_VK_MEM_EXT_HOST) {
        uint64_t align   = ctx->ext_host_align ? ctx->ext_host_align : 4096ULL;
        uint64_t aligned = (size_bytes + align - 1ULL) & ~(align - 1ULL);
        void *ptr = VirtualAlloc(NULL, (SIZE_T)aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!ptr) return false;
        if (!sc_vk_slab_import_host(ctx, ptr, aligned, extra_usage, true, out_slab)) {
            VirtualFree(ptr, 0, MEM_RELEASE);
            return false;
        }
        return true;
    }

    int32_t mt = ctx->mem_type_idx[kind];
    if (mt < 0) {
        fprintf(stderr, "[vk_core] memory kind %s unavailable on this device\n", sc_vk_mem_kind_name(kind));
        return false;
    }
    uint32_t heap_idx = ctx->mem_props.memoryTypes[mt].heapIndex;

    VkBufferCreateInfo buf_ci = {
        .sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size        = size_bytes,
        .usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                       VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                       extra_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE
    };

    VkBuffer buf = VK_NULL_HANDLE;
    VkResult vr = vkCreateBuffer(ctx->device, &buf_ci, NULL, &buf);
    if (vr != VK_SUCCESS) {
        fprintf(stderr, "[vk_core] vkCreateBuffer failed: %d\n", (int)vr);
        return false;
    }

    VkMemoryRequirements mem_req;
    vkGetBufferMemoryRequirements(ctx->device, buf, &mem_req);
    if (!(mem_req.memoryTypeBits & (1U << (uint32_t)mt))) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] mem_type %d incompatible with buffer memoryTypeBits 0x%x\n",
                mt, mem_req.memoryTypeBits);
        return false;
    }

    /* Dynamic <= 90% per-heap clamp + hard global <= 10.0 GB ceiling */
    if (ctx->heap_limit[heap_idx] > 0 &&
        ctx->heap_allocated[heap_idx] + mem_req.size > ctx->heap_limit[heap_idx]) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] heap[%u] clamp exceeded: alloc=%llu + req=%llu > limit=%llu\n",
                heap_idx,
                (unsigned long long)ctx->heap_allocated[heap_idx],
                (unsigned long long)mem_req.size,
                (unsigned long long)ctx->heap_limit[heap_idx]);
        return false;
    }
    if (ctx->total_allocated_bytes + mem_req.size > ctx->global_ceiling_bytes) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] global 10GB ceiling exceeded: total=%llu + req=%llu > %llu\n",
                (unsigned long long)ctx->total_allocated_bytes,
                (unsigned long long)mem_req.size,
                (unsigned long long)ctx->global_ceiling_bytes);
        return false;
    }

    VkMemoryAllocateFlagsInfo flags_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
    };
    VkMemoryAllocateInfo alloc_info = {
        .sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext           = &flags_info,
        .allocationSize  = mem_req.size,
        .memoryTypeIndex = (uint32_t)mt
    };

    VkDeviceMemory mem = VK_NULL_HANDLE;
    vr = vkAllocateMemory(ctx->device, &alloc_info, NULL, &mem);
    if (vr != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, buf, NULL);
        fprintf(stderr, "[vk_core] vkAllocateMemory(%s, %llu B) failed: %d\n",
                sc_vk_mem_kind_name(kind), (unsigned long long)mem_req.size, (int)vr);
        return false;
    }

    vr = vkBindBufferMemory(ctx->device, buf, mem, 0);
    if (vr != VK_SUCCESS) {
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }

    void *mapped = NULL;
    if (ctx->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vr = vkMapMemory(ctx->device, mem, 0, size_bytes, 0, &mapped);
        if (vr != VK_SUCCESS) {
            vkFreeMemory(ctx->device, mem, NULL);
            vkDestroyBuffer(ctx->device, buf, NULL);
            return false;
        }
    }

    VkBufferDeviceAddressInfo bda_info = {
        .sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf
    };
    VkDeviceAddress bda = vkGetBufferDeviceAddress(ctx->device, &bda_info);
    if (bda == 0) {
        if (mapped) vkUnmapMemory(ctx->device, mem);
        vkFreeMemory(ctx->device, mem, NULL);
        vkDestroyBuffer(ctx->device, buf, NULL);
        return false;
    }

    ctx->heap_allocated[heap_idx] += mem_req.size;
    ctx->total_allocated_bytes    += mem_req.size;

    out_slab->buffer          = buf;
    out_slab->memory          = mem;
    out_slab->bda             = bda;
    out_slab->mapped          = mapped;
    out_slab->size            = size_bytes;
    out_slab->alloc_size      = mem_req.size;
    out_slab->bump_off        = 0;
    out_slab->kind            = kind;
    out_slab->mem_type_index  = (uint32_t)mt;
    out_slab->heap_index      = heap_idx;
    out_slab->owns_host_alloc = false;
    return true;
}

bool sc_vk_slab_suballoc(
    sc_vk_slab_t    *slab,
    uint64_t         bytes,
    uint64_t         align,
    uint64_t        *out_off,
    VkDeviceAddress *out_bda,
    void           **out_mapped
) {
    if (!slab || bytes == 0) return false;
    if (align == 0) align = 64ULL;
    uint64_t off = (slab->bump_off + align - 1ULL) & ~(align - 1ULL);
    if (off + bytes > slab->size) return false;
    slab->bump_off = off + bytes;
    if (out_off)    *out_off    = off;
    if (out_bda)    *out_bda    = slab->bda + off;
    if (out_mapped) *out_mapped = slab->mapped ? ((uint8_t *)slab->mapped + off) : NULL;
    return true;
}

void sc_vk_slab_reset_bump(sc_vk_slab_t *slab) {
    if (slab) slab->bump_off = 0;
}

void sc_vk_slab_free(sc_vk_ctx_t *ctx, sc_vk_slab_t *slab) {
    if (!ctx || !slab) return;
    if (slab->kind == SC_VK_MEM_EXT_HOST) {
        if (slab->buffer) vkDestroyBuffer(ctx->device, slab->buffer, NULL);
        if (slab->memory) vkFreeMemory(ctx->device, slab->memory, NULL);
        if (slab->owns_host_alloc && slab->mapped) VirtualFree(slab->mapped, 0, MEM_RELEASE);
        if (ctx->ext_host_allocated >= slab->alloc_size) ctx->ext_host_allocated -= slab->alloc_size;
    } else {
        if (slab->mapped && slab->memory) vkUnmapMemory(ctx->device, slab->memory);
        if (slab->buffer) vkDestroyBuffer(ctx->device, slab->buffer, NULL);
        if (slab->memory) vkFreeMemory(ctx->device, slab->memory, NULL);
        if (slab->heap_index < SC_VK_MAX_HEAPS && ctx->heap_allocated[slab->heap_index] >= slab->alloc_size) {
            ctx->heap_allocated[slab->heap_index] -= slab->alloc_size;
        }
    }
    if (ctx->total_allocated_bytes >= slab->alloc_size) {
        ctx->total_allocated_bytes -= slab->alloc_size;
    }
    memset(slab, 0, sizeof(*slab));
}

bool sc_vk_timeline_create(sc_vk_ctx_t *ctx, uint64_t initial_val, VkSemaphore *out_sem) {
    if (!ctx || !out_sem) return false;
    VkSemaphoreTypeCreateInfo type_ci = {
        .sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue  = initial_val
    };
    VkSemaphoreCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &type_ci
    };
    return vkCreateSemaphore(ctx->device, &ci, NULL, out_sem) == VK_SUCCESS;
}

bool sc_vk_timeline_wait(sc_vk_ctx_t *ctx, VkSemaphore sem, uint64_t value, uint64_t timeout_ns) {
    if (!ctx || !sem) return false;
    uint64_t cur = 0ULL;
    if (vkGetSemaphoreCounterValue(ctx->device, sem, &cur) == VK_SUCCESS && cur >= value) {
        return true;
    }
    uint64_t rem_ns = timeout_ns;
    if (timeout_ns > 0ULL) {
        static int64_t qpc_freq = 0;
        if (qpc_freq == 0) {
            LARGE_INTEGER f;
            QueryPerformanceFrequency(&f);
            qpc_freq = f.QuadPart > 0 ? f.QuadPart : 10000000LL;
        }
        const uint64_t max_spin_ns = (timeout_ns < 150000ULL) ? timeout_ns : 150000ULL;
        const int64_t  spin_ticks  = (int64_t)(((int64_t)max_spin_ns * qpc_freq) / 1000000000LL);
        LARGE_INTEGER t0, now;
        QueryPerformanceCounter(&t0);
        for (;;) {
            for (int p = 0; p < 16; ++p) _mm_pause();
            if (vkGetSemaphoreCounterValue(ctx->device, sem, &cur) != VK_SUCCESS) break;
            if (cur >= value) return true;
            QueryPerformanceCounter(&now);
            if (now.QuadPart - t0.QuadPart >= spin_ticks) break;
        }
        if (timeout_ns != UINT64_MAX) {
            rem_ns = (timeout_ns > max_spin_ns) ? (timeout_ns - max_spin_ns) : 0ULL;
        }
    }
    VkSemaphoreWaitInfo wi = {
        .sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores    = &sem,
        .pValues        = &value
    };
    return vkWaitSemaphores(ctx->device, &wi, rem_ns) == VK_SUCCESS;
}

bool sc_vk_timeline_value(sc_vk_ctx_t *ctx, VkSemaphore sem, uint64_t *out_val) {
    if (!ctx || !sem || !out_val) return false;
    return vkGetSemaphoreCounterValue(ctx->device, sem, out_val) == VK_SUCCESS;
}

void sc_vk_timeline_destroy(sc_vk_ctx_t *ctx, VkSemaphore sem) {
    if (ctx && ctx->device && sem) vkDestroySemaphore(ctx->device, sem, NULL);
}

bool sc_vk_pipeline_create_spv(
    sc_vk_ctx_t                *ctx,
    const uint32_t             *spv_words,
    size_t                      spv_bytes,
    uint32_t                    push_const_size,
    uint32_t                    subgroup_size,
    const VkSpecializationInfo *spec_info,
    sc_vk_pipeline_t           *out_pipe
) {
    if (!ctx || !spv_words || spv_bytes == 0 || (spv_bytes & 3U) != 0 || !out_pipe) return false;
    if (push_const_size > ctx->max_push_const_size) {
        fprintf(stderr, "[vk_core] push_const_size %u > max %u\n", push_const_size, ctx->max_push_const_size);
        return false;
    }
    memset(out_pipe, 0, sizeof(*out_pipe));

    VkShaderModuleCreateInfo sm_ci = {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_bytes,
        .pCode    = spv_words
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &sm_ci, NULL, &mod) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset     = 0,
        .size       = push_const_size
    };
    VkPipelineLayoutCreateInfo pl_ci = {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = push_const_size ? 1U : 0U,
        .pPushConstantRanges    = push_const_size ? &pc_range : NULL
    };
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(ctx->device, &pl_ci, NULL, &layout) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx->device, mod, NULL);
        return false;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci = {
        .sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = subgroup_size
    };
    bool use_sg = subgroup_size != 0 && ctx->has_subgroup_control &&
                  subgroup_size >= ctx->min_subgroup_size && subgroup_size <= ctx->max_subgroup_size;

    VkPipelineShaderStageCreateInfo stage_ci = {
        .sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext               = use_sg ? &sg_ci : NULL,
        .flags               = (use_sg && ctx->has_full_subgroups)
                               ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0U,
        .stage               = VK_SHADER_STAGE_COMPUTE_BIT,
        .module              = mod,
        .pName               = "main",
        .pSpecializationInfo = spec_info
    };

    VkComputePipelineCreateInfo pipe_ci = {
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = stage_ci,
        .layout = layout
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult vr = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &pipe_ci, NULL, &pipe);
    vkDestroyShaderModule(ctx->device, mod, NULL);
    if (vr != VK_SUCCESS) {
        vkDestroyPipelineLayout(ctx->device, layout, NULL);
        fprintf(stderr, "[vk_core] vkCreateComputePipelines failed: %d\n", (int)vr);
        return false;
    }

    out_pipe->pipeline      = pipe;
    out_pipe->layout        = layout;
    out_pipe->push_size     = push_const_size;
    out_pipe->subgroup_size = use_sg ? subgroup_size : 0U;
    return true;
}

bool sc_vk_pipeline_create_file(
    sc_vk_ctx_t                *ctx,
    const char                 *spv_path,
    uint32_t                    push_const_size,
    uint32_t                    subgroup_size,
    const VkSpecializationInfo *spec_info,
    sc_vk_pipeline_t           *out_pipe
) {
    if (!ctx || !spv_path || !out_pipe) return false;
    FILE *fp = fopen(spv_path, "rb");
    if (!fp) {
        fprintf(stderr, "[vk_core] failed to open SPIR-V: %s\n", spv_path);
        return false;
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3L) != 0) {
        fclose(fp);
        return false;
    }
    uint32_t *words = (uint32_t *)malloc((size_t)sz);
    if (!words) {
        fclose(fp);
        return false;
    }
    size_t nr = fread(words, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) {
        free(words);
        return false;
    }
    bool ok = sc_vk_pipeline_create_spv(ctx, words, (size_t)sz, push_const_size, subgroup_size, spec_info, out_pipe);
    free(words);
    return ok;
}

void sc_vk_pipeline_destroy(sc_vk_ctx_t *ctx, sc_vk_pipeline_t *pipe) {
    if (!ctx || !ctx->device || !pipe) return;
    if (pipe->pipeline) vkDestroyPipeline(ctx->device, pipe->pipeline, NULL);
    if (pipe->layout)   vkDestroyPipelineLayout(ctx->device, pipe->layout, NULL);
    memset(pipe, 0, sizeof(*pipe));
}

bool sc_vk_cmd_alloc_one(sc_vk_ctx_t *ctx, bool transfer_queue, VkCommandBuffer *out_cmd) {
    if (!ctx || !out_cmd) return false;
    VkCommandBufferAllocateInfo ai = {
        .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool        = transfer_queue ? ctx->transfer_pool : ctx->compute_pool,
        .level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1
    };
    return vkAllocateCommandBuffers(ctx->device, &ai, out_cmd) == VK_SUCCESS;
}

void sc_vk_cmd_free_one(sc_vk_ctx_t *ctx, bool transfer_queue, VkCommandBuffer cmd) {
    if (!ctx || !ctx->device || !cmd) return;
    vkFreeCommandBuffers(ctx->device, transfer_queue ? ctx->transfer_pool : ctx->compute_pool, 1, &cmd);
}

bool sc_vk_cmd_begin_one_time(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
    };
    return vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
}

bool sc_vk_cmd_begin_secondary_reuse(VkCommandBuffer cmd) {
    VkCommandBufferInheritanceInfo inh = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO
    };
    VkCommandBufferBeginInfo bi = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags            = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
        .pInheritanceInfo = &inh
    };
    return vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
}

static void sc_vk_cmd_mem_barrier(
    VkCommandBuffer      cmd,
    VkPipelineStageFlags2 src_stage,
    VkAccessFlags2       src_access,
    VkPipelineStageFlags2 dst_stage,
    VkAccessFlags2       dst_access
) {
    VkMemoryBarrier2 mb = {
        .sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask  = src_stage,
        .srcAccessMask = src_access,
        .dstStageMask  = dst_stage,
        .dstAccessMask = dst_access
    };
    VkDependencyInfo dep = {
        .sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = 1,
        .pMemoryBarriers    = &mb
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void sc_vk_cmd_barrier_compute(VkCommandBuffer cmd) {
    sc_vk_cmd_mem_barrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

void sc_vk_cmd_barrier_compute_to_indirect(VkCommandBuffer cmd) {
    sc_vk_cmd_mem_barrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT);
}

void sc_vk_cmd_barrier_transfer_to_compute(VkCommandBuffer cmd) {
    sc_vk_cmd_mem_barrier(cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,       VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

void sc_vk_cmd_barrier_compute_to_transfer(VkCommandBuffer cmd) {
    sc_vk_cmd_mem_barrier(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,       VK_ACCESS_2_TRANSFER_READ_BIT);
}

void sc_vk_cmd_dispatch(
    VkCommandBuffer         cmd,
    const sc_vk_pipeline_t *pipe,
    const void             *push_data,
    uint32_t                gx,
    uint32_t                gy,
    uint32_t                gz
) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    if (pipe->push_size && push_data) {
        vkCmdPushConstants(cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pipe->push_size, push_data);
    }
    vkCmdDispatch(cmd, gx, gy, gz);
}

void sc_vk_cmd_dispatch_indirect(
    VkCommandBuffer         cmd,
    const sc_vk_pipeline_t *pipe,
    const void             *push_data,
    VkBuffer                indirect_buf,
    VkDeviceSize            indirect_off
) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    if (pipe->push_size && push_data) {
        vkCmdPushConstants(cmd, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pipe->push_size, push_data);
    }
    vkCmdDispatchIndirect(cmd, indirect_buf, indirect_off);
}

bool sc_vk_submit_timeline(
    sc_vk_ctx_t    *ctx,
    bool            use_transfer_queue,
    VkCommandBuffer cmd,
    VkSemaphore     wait_sem,
    uint64_t        wait_val,
    VkSemaphore     signal_sem,
    uint64_t        signal_val
) {
    if (!ctx || !cmd) return false;
    VkQueue q = use_transfer_queue ? ctx->transfer_queue : ctx->compute_queue;

    VkSemaphoreSubmitInfo wait_si = {
        .sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = wait_sem,
        .value     = wait_val,
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
    };
    VkSemaphoreSubmitInfo sig_si = {
        .sType     = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = signal_sem,
        .value     = signal_val,
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
    };
    VkCommandBufferSubmitInfo cmd_si = {
        .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = cmd
    };
    VkSubmitInfo2 si = {
        .sType                    = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount   = wait_sem ? 1U : 0U,
        .pWaitSemaphoreInfos      = wait_sem ? &wait_si : NULL,
        .commandBufferInfoCount   = 1U,
        .pCommandBufferInfos      = &cmd_si,
        .signalSemaphoreInfoCount = signal_sem ? 1U : 0U,
        .pSignalSemaphoreInfos    = signal_sem ? &sig_si : NULL
    };
    return vkQueueSubmit2(q, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS;
}

bool sc_vk_submit_sync(sc_vk_ctx_t *ctx, bool use_transfer_queue, VkCommandBuffer cmd) {
    if (!ctx || !cmd) return false;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (!sc_vk_timeline_create(ctx, 0, &sem)) return false;
    bool ok = sc_vk_submit_timeline(ctx, use_transfer_queue, cmd, VK_NULL_HANDLE, 0, sem, 1);
    if (ok) ok = sc_vk_timeline_wait(ctx, sem, 1, UINT64_MAX);
    sc_vk_timeline_destroy(ctx, sem);
    return ok;
}

bool sc_vk_copy_buffer_sync(
    sc_vk_ctx_t *ctx,
    VkBuffer     src,
    uint64_t     src_off,
    VkBuffer     dst,
    uint64_t     dst_off,
    uint64_t     size_bytes
) {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!sc_vk_cmd_alloc_one(ctx, true, &cmd)) return false;
    if (!sc_vk_cmd_begin_one_time(cmd)) {
        sc_vk_cmd_free_one(ctx, true, cmd);
        return false;
    }
    VkBufferCopy region = { .srcOffset = src_off, .dstOffset = dst_off, .size = size_bytes };
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    vkEndCommandBuffer(cmd);
    bool ok = sc_vk_submit_sync(ctx, true, cmd);
    sc_vk_cmd_free_one(ctx, true, cmd);
    return ok;
}

bool sc_vk_ts_pool_create(sc_vk_ctx_t *ctx, uint32_t count, VkQueryPool *out_pool) {
    if (!ctx || !out_pool || count == 0) return false;
    VkQueryPoolCreateInfo ci = {
        .sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType  = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = count
    };
    return vkCreateQueryPool(ctx->device, &ci, NULL, out_pool) == VK_SUCCESS;
}

void sc_vk_ts_pool_destroy(sc_vk_ctx_t *ctx, VkQueryPool pool) {
    if (ctx && ctx->device && pool) vkDestroyQueryPool(ctx->device, pool, NULL);
}

bool sc_vk_ts_elapsed_ns(sc_vk_ctx_t *ctx, VkQueryPool pool, uint32_t q_start, uint32_t q_end, double *out_ns) {
    if (!ctx || !pool || !out_ns || q_end <= q_start) return false;
    uint32_t count = (q_end - q_start) + 1U;
    uint64_t vals[32];
    if (count > 32U) return false;
    VkResult vr = vkGetQueryPoolResults(
        ctx->device, pool, q_start, count, count * sizeof(uint64_t), vals,
        sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (vr != VK_SUCCESS) return false;
    uint64_t delta = vals[q_end - q_start] - vals[0];
    *out_ns = (double)delta * (double)ctx->timestamp_period_ns;
    return true;
}
