/* rivulet - Vulkan compute backend (phase 2, full version)
 *
 * Execution modes (set via rv_vk_set_mode / model cfg):
 *   RV_VK_MODE_OFF    - CPU only, GPU untouched
 *   RV_VK_MODE_GPU    - all supported matvecs on the GPU
 *   RV_VK_MODE_HYBRID - each matvec split by rows: GPU does the top
 *                       slice, CPU threads do the bottom slice
 *                       concurrently (both at 100%)
 *
 * Weight cache: quantized/f16/f32 weight blocks are uploaded to a
 * device buffer ONCE per (layer) residency and reused for every token
 * (LLM decode touches the same layers every step, so a small LRU keyed
 * by host pointer covers the hot set). Byte-budgeted; the LRU evicts
 * least-recently-used blocks when the budget is exceeded. On
 * llvmpipe/lavapipe (CPU driver) this collapses to a memcpy once.
 *
 * Shaders: one invocation computes one output element for one input
 * vector (row matvec with in-shader dequant for F16/Q8_0). Push
 * constants carry cols/row0/row1/nvec so a single pipeline serves full
 * and row-range dispatches (hybrid split, batch ingest).
 */
#define VK_USE_PLATFORM_XLIB_KHR 0
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#include "rv_vk.h"
#include "rv_gguf.h"
#include "rv_log.h"

#include <vulkan/vulkan.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <inttypes.h>
#include <time.h>

#define RV_VK_WG_SIZE 64

/* default device weight-cache budget: 3 GiB (tunable via
 * rv_vk_set_weight_budget or RV_VK_BUDGET_MB). LRU with a cyclic
 * layer walk degenerates when the budget is under the working set,
 * so we default generously; the device maxStorageBufferRange caps it. */
#define RV_VK_DEFAULT_BUDGET (3ull << 30)

struct wentry {
    const void *host;      /* host pointer of the weight block */
    uint64_t bytes;
    int seg;               /* W segment index */
    uint64_t dev_off;      /* offset within the segment */
    uint64_t last_use;
    uint64_t hash;         /* sampled content hash (stale-pointer guard) */
    int type;              /* RV_TENSOR_* */
    struct wentry *next, *prev;   /* LRU list, MRU at head */
};

/* freed device spans available for reuse (first-fit) */
struct wfree {
    int seg;
    uint64_t off, bytes;
    struct wfree *next;
};

/* FNV-1a over the first and last 4 KiB of the block - enough to detect
 * a different matrix allocated at a recycled address. */
static uint64_t whash(const void *p, uint64_t bytes) {
    const unsigned char *c = p;
    uint64_t h = 1469598103934665603ull;
    uint64_t n = bytes < 4096 ? bytes : 4096;
    for (uint64_t i = 0; i < n; i++) {
        h ^= c[i]; h *= 1099511628211ull;
    }
    if (bytes > 8192) {
        c = (const unsigned char *)p + (bytes - 4096);
        for (uint64_t i = 0; i < 4096; i++) {
            h ^= c[i]; h *= 1099511628211ull;
        }
    }
    return h;
}

#define RV_VK_WSEGMENTS 16

struct buf {
    VkBuffer b;
    VkDeviceMemory m;
    void *map;
};
struct rv_vk {
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;

    /* one pipeline per weight type */
    VkPipeline pipe_f32, pipe_f16, pipe_q8_0, pipe_q4_0, pipe_q4_k,
               pipe_q5_0, pipe_q6_k, pipe_q4_1, pipe_q5_1, pipe_bf16,
               pipe_q2_k, pipe_q3_k, pipe_q5_k;
    VkPipelineLayout playout;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkDescriptorSet ds;

    /* big device buffers: W is split into segments (devices cap a
     * single storage buffer range, e.g. llvmpipe 128 MiB) */
    struct buf wseg[RV_VK_WSEGMENTS];
    int wseg_n;                /* active segments */
    int wseg_full;             /* no more segments can be added (budget/VRAM) */
    int quiet_alloc;           /* suppress expected allocation-failure logs */
    uint64_t wseg_cap;         /* per-segment capacity (bytes) */
    uint64_t wtotal;           /* total cached bytes capacity */
    VkBuffer xbuf, ybuf;
    VkDeviceMemory xmem, ymem;
    void *xmap, *ymap;
    uint64_t xcap, ycap;

    /* weight cache */
    struct wentry *lru_head, *lru_tail;  /* MRU .. LRU */
    uint64_t lru_clock;
    uint64_t budget;                     /* max bytes on device */
    uint64_t used;                       /* current bytes */
    uint64_t highwater;                  /* device offset bump allocator */
    uint64_t uploads, upload_bytes;      /* stats */
    uint64_t hits, misses;
    uint64_t dispatch_ns, dispatch_n;    /* wall time spent inside dispatches */
    uint64_t lookup_ns;                  /* wall time spent in cache lookup */
    uint64_t copy_ns;                    /* x upload + y download */
    uint64_t type_ns[16], type_n[16], type_bytes[16]; /* per tensor type */
    struct wfree *free_list;
    uint64_t seg_active, seg_bump;       /* bump-allocator cursor */

    /* host-visible staging buffer for uploading weights into VRAM.
     * Discrete GPUs expose their real VRAM as DEVICE_LOCAL without
     * HOST_VISIBLE, so we cannot memcpy straight into a weight segment;
     * we bounce through this buffer with vkCmdCopyBuffer instead. */
    VkBuffer stage_buf;
    VkDeviceMemory stage_mem;
    void *stage_map;
    uint64_t stage_cap;

    rv_vk_mode mode;
    int verbose;

    VkPhysicalDeviceProperties props;
    VkPhysicalDeviceMemoryProperties memprops;
    uint64_t align;   /* min storage-buffer offset alignment (>= 4) */
    int has_warp32;   /* compute subgroup arithmetic with subgroupSize 32 */
};

/* how a buffer should be placed */
enum {
    RV_MEM_DEVICE = 0,  /* prefer real device-local VRAM (weights) */
    RV_MEM_HOST,        /* must be host-visible; prefer BAR/device-local (x/y) */
    RV_MEM_STAGING,     /* must be host-visible; prefer system RAM (uploads) */
};

/* Pick a memory type. The important case: on discrete GPUs the large
 * DEVICE_LOCAL heap is usually NOT host-visible, while the host-visible
 * + DEVICE_LOCAL type is a tiny BAR window (256 MiB on Pascal). The old
 * code always demanded host-visible+device-local and then tried to put
 * a 1 GiB weight segment in that tiny window, which always failed. */
static uint32_t pick_memtype(rv_vk *v, uint32_t type_bits, int mode) {
    VkPhysicalDeviceMemoryProperties *mp = &v->memprops;
    uint32_t best = UINT32_MAX;
    int best_score = -1000000;
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i)))
            continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        int vis = !!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        int coh = !!(f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        int loc = !!(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        int cached = !!(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        int score;
        if (mode == RV_MEM_DEVICE) {
            /* real VRAM first, and prefer non-host-visible (the big heap) */
            score = (loc ? 8 : 0) + (vis ? 0 : 4) + (coh ? 1 : 0);
        } else if (mode == RV_MEM_STAGING) {
            if (!vis)
                continue;
            /* system RAM, not the small BAR window */
            score = (coh ? 8 : 0) + (loc ? 0 : 4) + (cached ? 1 : 0);
        } else { /* RV_MEM_HOST: x/y, written and read by the CPU on
                  * every dispatch.  Host-cached system memory wins by a
                  * mile: reading results back out of the uncached BAR
                  * window runs at ~25 MB/s, which dominated a decode
                  * step before this preference was added. */
            if (!vis)
                continue;
            score = (coh ? 8 : 0) + (cached ? 16 : 0) + (loc ? 2 : 0);
        }
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    return best;
}

static uint64_t heap_size_for(rv_vk *v, uint32_t memtype) {
    uint32_t hi = v->memprops.memoryTypes[memtype].heapIndex;
    if (hi >= v->memprops.memoryHeapCount)
        return 0;
    return v->memprops.memoryHeaps[hi].size;
}

static uint64_t largest_device_local_heap(rv_vk *v) {
    uint64_t best = 0;
    for (uint32_t i = 0; i < v->memprops.memoryHeapCount; i++)
        if ((v->memprops.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            v->memprops.memoryHeaps[i].size > best)
            best = v->memprops.memoryHeaps[i].size;
    return best;
}

static int make_buffer(rv_vk *v, uint64_t size, VkBufferUsageFlags usage,
                       int mode, struct buf *out) {
    memset(out, 0, sizeof(*out));
    VkBufferCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(v->dev, &ci, NULL, &out->b) != VK_SUCCESS)
        return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(v->dev, out->b, &mr);
    uint64_t sz = (mr.size + mr.alignment - 1) & ~(mr.alignment - 1);
    uint32_t mt = pick_memtype(v, mr.memoryTypeBits, mode);
    if (mt == UINT32_MAX) {
        RV_ERROR("vulkan: no suitable memory type (mode %d)", mode);
        vkDestroyBuffer(v->dev, out->b, NULL);
        out->b = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = sz,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(v->dev, &ai, NULL, &out->m) != VK_SUCCESS) {
        if (!v->quiet_alloc)
            RV_ERROR("vulkan: allocate %" PRIu64 " bytes failed (heap %.1f MiB, %s)",
                     sz, heap_size_for(v, mt) / 1048576.0,
                     (v->memprops.memoryTypes[mt].propertyFlags &
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "device-local" : "host");
        vkDestroyBuffer(v->dev, out->b, NULL);
        out->b = VK_NULL_HANDLE;
        return -1;
    }
    vkBindBufferMemory(v->dev, out->b, out->m, 0);
    if (v->memprops.memoryTypes[mt].propertyFlags &
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (vkMapMemory(v->dev, out->m, 0, sz, 0, &out->map) != VK_SUCCESS) {
            vkFreeMemory(v->dev, out->m, NULL);
            vkDestroyBuffer(v->dev, out->b, NULL);
            out->m = VK_NULL_HANDLE;
            out->b = VK_NULL_HANDLE;
            return -1;
        }
    }
    return 0;
}

/* --- shaders (generated by scripts/spv_bundle.py) --- */
#include "rv_vk_spv.h"

static const char *vk_err_str(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return "success";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "out of host memory";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "out of device memory";
    case VK_ERROR_INITIALIZATION_FAILED: return "initialization failed";
    case VK_ERROR_DEVICE_LOST: return "device lost";
    case VK_ERROR_MEMORY_MAP_FAILED: return "memory map failed";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "extension not present";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "feature not present";
    case VK_ERROR_TOO_MANY_OBJECTS: return "too many objects";
    default: return "unknown vulkan error";
    }
}

#define VKCHK(x, what)                                                     \
    do {                                                                   \
        VkResult _r = (x);                                                 \
        if (_r != VK_SUCCESS) {                                            \
            RV_ERROR("vulkan: %s: %s", (what), vk_err_str(_r));            \
            return -1;                                                     \
        }                                                                  \
    } while (0)

#define VKCHK_GOTO(x, what)                                                \
    do {                                                                   \
        VkResult _r = (x);                                                 \
        if (_r != VK_SUCCESS) {                                            \
            RV_ERROR("vulkan: %s: %s", (what), vk_err_str(_r));            \
            goto fail;                                                     \
        }                                                                  \
    } while (0)

static uint32_t find_compute_qfamily(VkPhysicalDevice pdev) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &n, NULL);
    VkQueueFamilyProperties *props = malloc(n * sizeof(*props));
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &n, props);
    uint32_t pick = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++)
        if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            if (!(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                pick = i;
                break;
            }
            if (pick == UINT32_MAX)
                pick = i;
        }
    free(props);
    return pick;
}



static int make_pipeline(rv_vk *v, const uint32_t *spv, uint32_t spv_len,
                         VkPipeline *out) {
    VkShaderModule sm;
    VkShaderModuleCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_len,
        .pCode = spv,
    };
    VKCHK(vkCreateShaderModule(v->dev, &sci, NULL, &sm), "shader module");
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = v->playout,
    };
    VkResult r = vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cpci, NULL, out);
    vkDestroyShaderModule(v->dev, sm, NULL);
    VKCHK(r, "compute pipeline");
    return 0;
}

rv_vk *rv_vk_create(int verbose) {
    rv_vk *v = calloc(1, sizeof(*v));
    v->verbose = verbose;
    v->budget = RV_VK_DEFAULT_BUDGET;
    {
        const char *e = getenv("RV_VK_BUDGET_MB");
        if (e)
            v->budget = (uint64_t)atoll(e) << 20;
    }
    v->mode = RV_VK_MODE_GPU;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "rivulet",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &v->inst) != VK_SUCCESS) {
        RV_ERROR("vulkan: no instance (loader or ICD missing; set VK_ICD_FILENAMES)");
        free(v);
        return NULL;
    }

    uint32_t np = 0;
    vkEnumeratePhysicalDevices(v->inst, &np, NULL);
    if (np == 0) {
        RV_ERROR("vulkan: no physical devices");
        goto fail;
    }
    VkPhysicalDevice *devs = malloc(np * sizeof(*devs));
    vkEnumeratePhysicalDevices(v->inst, &np, devs);
    uint32_t pick = 0;
    for (uint32_t i = 0; i < np; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
            pick = i;
            break;
        }
    }
    v->pdev = devs[pick];
    free(devs);
    vkGetPhysicalDeviceProperties(v->pdev, &v->props);
    vkGetPhysicalDeviceMemoryProperties(v->pdev, &v->memprops);
    v->align = (uint64_t)v->props.limits.minStorageBufferOffsetAlignment;
    if (v->align < 4)
        v->align = 4;
    {
        /* The coalesced K-quant shaders reduce a whole 32-lane workgroup
         * with subgroupAdd(), which is only correct when the subgroup is
         * exactly the 32 invocations we launched.  Anything else falls
         * back to the CPU for those tensor types (see matvec_typed). */
        VkPhysicalDeviceSubgroupProperties sp = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &sp,
        };
        vkGetPhysicalDeviceProperties2(v->pdev, &p2);
        v->has_warp32 = (sp.subgroupSize == 32) &&
                        (sp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                        (sp.supportedOperations &
                         VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
        if (v->verbose)
            RV_INFO("vulkan: subgroup size %u, warp32 kernels %s",
                    sp.subgroupSize, v->has_warp32 ? "on" : "off (CPU fallback)");
    }

    v->qfamily = find_compute_qfamily(v->pdev);
    if (v->qfamily == UINT32_MAX) {
        RV_ERROR("vulkan: no compute queue");
        goto fail;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = v->qfamily,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VKCHK_GOTO(vkCreateDevice(v->pdev, &dci, NULL, &v->dev), "create device");
    vkGetDeviceQueue(v->dev, v->qfamily, 0, &v->queue);

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = v->qfamily,
    };
    VKCHK_GOTO(vkCreateCommandPool(v->dev, &pci, NULL, &v->pool), "command pool");

    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = v->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VKCHK_GOTO(vkAllocateCommandBuffers(v->dev, &cai, &v->cmd), "alloc cmdbuf");

    /* one descriptor set layout shared by all pipelines: W, x, y */
    VkDescriptorSetLayoutBinding binds[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = binds,
    };
    VKCHK_GOTO(vkCreateDescriptorSetLayout(v->dev, &dslci, NULL, &v->dsl), "dsl");
    static const VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 16, /* cols, row0, row1, nvec */
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &v->dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VKCHK_GOTO(vkCreatePipelineLayout(v->dev, &plci, NULL, &v->playout), "pipeline layout");

    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_f32_spv, rv_vk_matvec_f32_spv_len, &v->pipe_f32),
               "f32 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_f16_spv, rv_vk_matvec_f16_spv_len, &v->pipe_f16),
               "f16 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q8_0_spv, rv_vk_matvec_q8_0_spv_len, &v->pipe_q8_0),
               "q8_0 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q4_0_spv, rv_vk_matvec_q4_0_spv_len, &v->pipe_q4_0),
               "q4_0 pipeline");
    if (v->has_warp32) {
        VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q4_k_spv, rv_vk_matvec_q4_k_spv_len, &v->pipe_q4_k),
                   "q4_k pipeline");
    }
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q5_0_spv, rv_vk_matvec_q5_0_spv_len, &v->pipe_q5_0),
               "q5_0 pipeline");
    if (v->has_warp32) {
        VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q6_k_spv, rv_vk_matvec_q6_k_spv_len, &v->pipe_q6_k),
                   "q6_k pipeline");
    }
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q4_1_spv, rv_vk_matvec_q4_1_spv_len, &v->pipe_q4_1),
               "q4_1 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q5_1_spv, rv_vk_matvec_q5_1_spv_len, &v->pipe_q5_1),
               "q5_1 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_bf16_spv, rv_vk_matvec_bf16_spv_len, &v->pipe_bf16),
               "bf16 pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q2_k_spv, rv_vk_matvec_q2_k_spv_len, &v->pipe_q2_k),
               "q2_k pipeline");
    VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q3_k_spv, rv_vk_matvec_q3_k_spv_len, &v->pipe_q3_k),
               "q3_k pipeline");
    if (v->has_warp32) {
        VKCHK_GOTO(make_pipeline(v, rv_vk_matvec_q5_k_spv, rv_vk_matvec_q5_k_spv_len, &v->pipe_q5_k),
                   "q5_k pipeline");
    }

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHK_GOTO(vkCreateFence(v->dev, &fci, NULL, &v->fence), "fence");

    VkDescriptorPoolSize poolsz = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 16,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 16,
        .poolSizeCount = 1,
        .pPoolSizes = &poolsz,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
    };
    VKCHK_GOTO(vkCreateDescriptorPool(v->dev, &dpci, NULL, &v->dpool), "descriptor pool");
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = v->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &v->dsl,
    };
    VKCHK_GOTO(vkAllocateDescriptorSets(v->dev, &dsai, &v->ds), "alloc ds");

    if (verbose) {
        RV_INFO("vulkan: device '%s' (api %u.%u.%u) %s",
                v->props.deviceName,
                VK_VERSION_MAJOR(v->props.apiVersion),
                VK_VERSION_MINOR(v->props.apiVersion),
                VK_VERSION_PATCH(v->props.apiVersion),
                v->props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? "(CPU driver)" : "");
        if (verbose > 1) {
            RV_INFO("vulkan: max workgroups %u x %u x %u, workgroup size %u",
                    v->props.limits.maxComputeWorkGroupCount[0],
                    v->props.limits.maxComputeWorkGroupCount[1],
                    v->props.limits.maxComputeWorkGroupCount[2],
                    v->props.limits.maxComputeWorkGroupSize[0]);
            for (uint32_t i = 0; i < v->memprops.memoryHeapCount; i++) {
                const VkMemoryHeap *h = &v->memprops.memoryHeaps[i];
                RV_INFO("vulkan: heap %u: %.0f MiB%s", i, h->size / 1048576.0,
                        (h->flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " device-local" : "");
            }
            for (uint32_t i = 0; i < v->memprops.memoryTypeCount; i++) {
                const VkMemoryType *t = &v->memprops.memoryTypes[i];
                RV_INFO("vulkan: type %u: heap %u%s%s%s%s", i, t->heapIndex,
                        (t->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? " device-local" : "",
                        (t->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? " host-visible" : "",
                        (t->propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? " coherent" : "",
                        (t->propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? " cached" : "");
            }
        }
    }
    return v;
fail:
    vkDestroyInstance(v->inst, NULL);
    free(v);
    return NULL;
}

void rv_vk_set_mode(rv_vk *vk, rv_vk_mode mode) {
    if (vk)
        vk->mode = mode;
}

rv_vk_mode rv_vk_get_mode(const rv_vk *vk) { return vk ? vk->mode : RV_VK_MODE_OFF; }

void rv_vk_set_weight_budget(rv_vk *vk, uint64_t bytes) {
    if (vk && bytes >= (1ull << 20))
        vk->budget = bytes;
}

void rv_vk_stats(const rv_vk *vk, uint64_t *uploads, uint64_t *upload_bytes,
                 uint64_t *cached, uint64_t *hits, uint64_t *misses) {
    if (!vk) return;
    if (uploads) *uploads = vk->uploads;
    if (upload_bytes) *upload_bytes = vk->upload_bytes;
    if (cached) *cached = vk->used;
    if (hits) *hits = vk->hits;
    if (misses) *misses = vk->misses;
}

void rv_vk_destroy(rv_vk *vk) {
    if (!vk)
        return;
    if (vk->verbose && vk->uploads) {
        int n = 0;
        for (struct wentry *e = vk->lru_head; e; e = e->next) n++;
        RV_INFO("vulkan: %llu uploads (%.1f MiB), cache hits %llu / misses %llu, "
                "%d entries alive, used %.1f MiB, %d segments x %.0f MiB",
                (unsigned long long)vk->uploads,
                vk->upload_bytes / 1048576.0,
                (unsigned long long)vk->hits, (unsigned long long)vk->misses,
                n, vk->used / 1048576.0, vk->wseg_n,
                vk->wseg_cap / 1048576.0);
        if (vk->dispatch_n) {
            double dn = (double)vk->dispatch_n;
            RV_INFO("vulkan: %llu dispatches: submit+wait %.1f s "
                    "(%.3f ms each), cache lookup %.2f s, x/y copies %.2f s",
                    (unsigned long long)vk->dispatch_n,
                    (double)vk->dispatch_ns / 1e9,
                    (double)vk->dispatch_ns / 1e6 / dn,
                    (double)vk->lookup_ns / 1e9,
                    (double)vk->copy_ns / 1e9);
            static const char *tn[16] = {
                "F32", "F16", "Q4_0", "Q4_1", "-", "-", "Q5_0", "Q5_1",
                "Q8_0", "-", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "-",
            };
            for (int i = 0; i < 16; i++) {
                if (!vk->type_n[i]) continue;
                double sec = (double)vk->type_ns[i] / 1e9;
                double gb = (double)vk->type_bytes[i] / 1e9;
                RV_INFO("vulkan:   %-5s %6llu calls %7.3f s  %6.3f ms/call  "
                        "%6.2f GB total  %6.2f GB/s",
                        tn[i], (unsigned long long)vk->type_n[i], sec,
                        (double)vk->type_ns[i] / 1e6 / (double)vk->type_n[i],
                        gb, sec > 0 ? gb / sec : 0.0);
            }
        }
    }
    for (int i = 0; i < vk->wseg_n; i++) {
        if (vk->wseg[i].map) vkUnmapMemory(vk->dev, vk->wseg[i].m);
        if (vk->wseg[i].b) vkDestroyBuffer(vk->dev, vk->wseg[i].b, NULL);
        if (vk->wseg[i].m) vkFreeMemory(vk->dev, vk->wseg[i].m, NULL);
    }
    if (vk->xmap) vkUnmapMemory(vk->dev, vk->xmem);
    if (vk->ymap) vkUnmapMemory(vk->dev, vk->ymem);
    if (vk->xbuf) vkDestroyBuffer(vk->dev, vk->xbuf, NULL);
    if (vk->ybuf) vkDestroyBuffer(vk->dev, vk->ybuf, NULL);
    if (vk->xmem) vkFreeMemory(vk->dev, vk->xmem, NULL);
    if (vk->ymem) vkFreeMemory(vk->dev, vk->ymem, NULL);
    if (vk->stage_map) vkUnmapMemory(vk->dev, vk->stage_mem);
    if (vk->stage_buf) vkDestroyBuffer(vk->dev, vk->stage_buf, NULL);
    if (vk->stage_mem) vkFreeMemory(vk->dev, vk->stage_mem, NULL);
    if (vk->fence) vkDestroyFence(vk->dev, vk->fence, NULL);
    if (vk->pipe_f32) vkDestroyPipeline(vk->dev, vk->pipe_f32, NULL);
    if (vk->pipe_f16) vkDestroyPipeline(vk->dev, vk->pipe_f16, NULL);
    if (vk->pipe_q8_0) vkDestroyPipeline(vk->dev, vk->pipe_q8_0, NULL);
    if (vk->pipe_q4_0) vkDestroyPipeline(vk->dev, vk->pipe_q4_0, NULL);
    if (vk->pipe_q4_k) vkDestroyPipeline(vk->dev, vk->pipe_q4_k, NULL);
    if (vk->pipe_q5_0) vkDestroyPipeline(vk->dev, vk->pipe_q5_0, NULL);
    if (vk->pipe_q6_k) vkDestroyPipeline(vk->dev, vk->pipe_q6_k, NULL);
    if (vk->pipe_q4_1) vkDestroyPipeline(vk->dev, vk->pipe_q4_1, NULL);
    if (vk->pipe_q5_1) vkDestroyPipeline(vk->dev, vk->pipe_q5_1, NULL);
    if (vk->pipe_bf16) vkDestroyPipeline(vk->dev, vk->pipe_bf16, NULL);
    if (vk->pipe_q2_k) vkDestroyPipeline(vk->dev, vk->pipe_q2_k, NULL);
    if (vk->pipe_q3_k) vkDestroyPipeline(vk->dev, vk->pipe_q3_k, NULL);
    if (vk->pipe_q5_k) vkDestroyPipeline(vk->dev, vk->pipe_q5_k, NULL);
    if (vk->playout) vkDestroyPipelineLayout(vk->dev, vk->playout, NULL);
    if (vk->dpool) vkDestroyDescriptorPool(vk->dev, vk->dpool, NULL);
    if (vk->dsl) vkDestroyDescriptorSetLayout(vk->dev, vk->dsl, NULL);
    if (vk->pool) vkDestroyCommandPool(vk->dev, vk->pool, NULL);
    if (vk->dev) vkDestroyDevice(vk->dev, NULL);
    if (vk->inst) vkDestroyInstance(vk->inst, NULL);
    while (vk->lru_head) {
        struct wentry *e = vk->lru_head;
        vk->lru_head = e->next;
        free(e);
    }
    while (vk->free_list) {
        struct wfree *f = vk->free_list;
        vk->free_list = f->next;
        free(f);
    }
    free(vk);
}

/* --- weight cache ------------------------------------------------------- */

static void lru_unlink(rv_vk *v, struct wentry *e) {
    if (e->prev) e->prev->next = e->next; else v->lru_head = e->next;
    if (e->next) e->next->prev = e->prev; else v->lru_tail = e->prev;
    e->next = e->prev = NULL;
}

static void lru_push_front(rv_vk *v, struct wentry *e) {
    e->prev = NULL;
    e->next = v->lru_head;
    if (v->lru_head) v->lru_head->prev = e;
    v->lru_head = e;
    if (!v->lru_tail) v->lru_tail = e;
}

/* ensure at least one segment exists; segments are capped at
 * min(budget, maxStorageBufferRange, device-local heap) so a single
 * tensor always fits in one segment (shader addresses within one
 * bound range). Returns 0 ok. */
static int wseg_init(rv_vk *v) {
    if (v->wseg_n > 0)
        return 0;

    uint64_t cap = v->budget;
    if (cap > (uint64_t)v->props.limits.maxStorageBufferRange)
        cap = v->props.limits.maxStorageBufferRange;
    if (cap > (1ull << 30))
        cap = 1ull << 30;

    /* never ask for more than the real VRAM heap; keep headroom for the
     * driver, x/y buffers and any desktop compositor use. */
    uint64_t vram = largest_device_local_heap(v);
    if (vram && v->budget > vram * 9 / 10)
        v->budget = vram * 9 / 10;
    if (vram && cap > vram * 9 / 10)
        cap = vram * 9 / 10;
    if (cap < (16ull << 20))
        cap = 16ull << 20;

    /* Allocate real device-local memory (unmapped on discrete GPUs). If
     * that fails, halve the segment size before giving up; fall back to
     * host-visible memory only as a last resort (CPU drivers, tiny
     * integrated GPUs). */
    uint64_t try_cap = cap;
    while (try_cap >= (16ull << 20)) {
        if (make_buffer(v, try_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        RV_MEM_DEVICE, &v->wseg[0]) == 0) {
            cap = try_cap;
            break;
        }
        try_cap /= 2;
    }
    if (v->wseg[0].b == VK_NULL_HANDLE) {
        if (make_buffer(v, cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        RV_MEM_HOST, &v->wseg[0]) != 0)
            return -1;
    }
    v->wseg_n = 1;
    v->wseg_cap = cap;
    v->wtotal = cap;
    v->wseg_full = 0;
    return 0;
}

/* add a segment (up to RV_VK_WSEGMENTS) while staying inside the byte
 * budget.  This is the key streaming invariant: the cache never asks
 * the driver for more VRAM than it was told it may use.  When the budget
 * is exhausted the caller evicts LRU entries and reuses their spans. */
static int wseg_add(rv_vk *v) {
    if (v->wseg_n >= RV_VK_WSEGMENTS || v->wseg_full)
        return -1;
    if (v->wtotal + v->wseg_cap > v->budget) {
        v->wseg_full = 1;
        if (v->verbose)
            RV_INFO("vulkan: weight cache reached budget (%.1f MiB); "
                    "streaming layers through %d segments",
                    v->budget / 1048576.0, v->wseg_n);
        return -1;
    }
    /* A failed grow is not fatal: the cache can still evict and reuse
     * the segments it already owns.  Do not spam the log per tensor. */
    v->quiet_alloc = 1;
    int rc = make_buffer(v, v->wseg_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         RV_MEM_DEVICE, &v->wseg[v->wseg_n]);
    v->quiet_alloc = 0;
    if (rc != 0) {
        v->wseg_full = 1;
        if (v->verbose)
            RV_INFO("vulkan: cannot grow weight cache beyond %d x %.1f MiB; "
                    "streaming with eviction",
                    v->wseg_n, v->wseg_cap / 1048576.0);
        return -1;
    }
    v->wseg_n++;
    v->wtotal += v->wseg_cap;
    return 0;
}

static int ensure_x(rv_vk *v, uint64_t bytes) {
    if (v->xcap >= bytes)
        return 0;
    if (v->xmap) {
        vkUnmapMemory(v->dev, v->xmem);
        vkDestroyBuffer(v->dev, v->xbuf, NULL);
        vkFreeMemory(v->dev, v->xmem, NULL);
        v->xmap = NULL;
    }
    struct buf b;
    if (make_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    RV_MEM_HOST, &b) != 0)
        return -1;
    v->xbuf = b.b; v->xmem = b.m; v->xmap = b.map; v->xcap = bytes;
    return 0;
}

static int ensure_y(rv_vk *v, uint64_t bytes) {
    if (v->ycap >= bytes)
        return 0;
    if (v->ymap) {
        vkUnmapMemory(v->dev, v->ymem);
        vkDestroyBuffer(v->dev, v->ybuf, NULL);
        vkFreeMemory(v->dev, v->ymem, NULL);
        v->ymap = NULL;
    }
    struct buf b;
    if (make_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    RV_MEM_HOST, &b) != 0)
        return -1;
    v->ybuf = b.b; v->ymem = b.m; v->ymap = b.map; v->ycap = bytes;
    return 0;
}

/* grow the host-visible staging buffer used to upload weights to VRAM */
static int ensure_stage(rv_vk *v, uint64_t bytes) {
    if (v->stage_cap >= bytes)
        return 0;
    if (v->stage_map) {
        vkUnmapMemory(v->dev, v->stage_mem);
        vkDestroyBuffer(v->dev, v->stage_buf, NULL);
        vkFreeMemory(v->dev, v->stage_mem, NULL);
        v->stage_map = NULL;
        v->stage_buf = VK_NULL_HANDLE;
        v->stage_mem = VK_NULL_HANDLE;
    }
    struct buf b;
    if (make_buffer(v, bytes,
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    RV_MEM_STAGING, &b) != 0)
        return -1;
    v->stage_buf = b.b; v->stage_mem = b.m; v->stage_map = b.map;
    v->stage_cap = bytes;
    return 0;
}

/* copy a weight block into its device span. If the segment is directly
 * mapped (CPU drivers / integrated GPUs) this is a plain memcpy;
 * otherwise bounce through staging with a one-shot transfer submit.
 * `alloc` is `bytes` rounded up to the descriptor offset alignment. */
static int wcache_upload(rv_vk *v, int seg, uint64_t off,
                         const void *src, uint64_t bytes, uint64_t alloc) {
    if (v->wseg[seg].map) {
        memcpy((char *)v->wseg[seg].map + off, src, bytes);
        return 0;
    }
    if (ensure_stage(v, alloc) != 0)
        return -1;
    memcpy(v->stage_map, src, bytes);
    if (alloc > bytes)
        memset((char *)v->stage_map + bytes, 0, alloc - bytes);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(v->cmd, 0);
    VKCHK(vkBeginCommandBuffer(v->cmd, &bi), "begin upload");
    VkBufferCopy rc = {.srcOffset = 0, .dstOffset = off, .size = alloc};
    vkCmdCopyBuffer(v->cmd, v->stage_buf, v->wseg[seg].b, 1, &rc);
    VKCHK(vkEndCommandBuffer(v->cmd), "end upload");

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    VKCHK(vkQueueSubmit(v->queue, 1, &si, v->fence), "submit upload");
    VKCHK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX),
          "wait upload");
    vkResetFences(v->dev, 1, &v->fence);
    return 0;
}

/* evict the least-recently-used entry and return its span to the free list */
static void wcache_evict_tail(rv_vk *v) {
    struct wentry *e = v->lru_tail;
    if (!e)
        return;
    lru_unlink(v, e);
    v->used -= e->bytes;
    struct wfree *f = malloc(sizeof(*f));
    if (f) {
        f->seg = e->seg;
        f->off = e->dev_off;
        f->bytes = e->bytes;
        f->next = v->free_list;
        v->free_list = f;
    }
    free(e);
}

/* remove a specific entry (used to roll back a failed group upload) */
static void wcache_drop(rv_vk *v, struct wentry *e) {
    if (!e)
        return;
    lru_unlink(v, e);
    v->used -= e->bytes;
    struct wfree *f = malloc(sizeof(*f));
    if (f) {
        f->seg = e->seg;
        f->off = e->dev_off;
        f->bytes = e->bytes;
        f->next = v->free_list;
        v->free_list = f;
    }
    free(e);
}

static int wcache_lookup(rv_vk *v, const void *host, uint64_t bytes,
                         int type, uint64_t alloc, int *seg_out,
                         uint64_t *off_out) {
    uint64_t hsh = whash(host, bytes);
    for (struct wentry *e = v->lru_head; e; e = e->next)
        if (e->host == host && e->type == type && e->bytes == alloc &&
            e->hash == hsh) {
            e->last_use = ++v->lru_clock;
            lru_unlink(v, e);
            lru_push_front(v, e);
            v->hits++;
            *seg_out = e->seg;
            *off_out = e->dev_off;
            return 0;
        }
    return -1;
}

/* allocate a device span: first-fit from the free list, else bump in the
 * active segment, else add a segment, else evict and retry. */
static int wcache_alloc_span(rv_vk *v, uint64_t alloc, int *seg_out,
                             uint64_t *off_out) {
    int seg = -1;
    uint64_t off = UINT64_MAX;
    for (struct wfree **pp = &v->free_list; *pp; pp = &(*pp)->next) {
        if ((*pp)->bytes >= alloc) {
            seg = (*pp)->seg;
            off = (*pp)->off;
            struct wfree *dead = *pp;
            if (dead->bytes >= alloc + v->align) {   /* split the span */
                dead->off += alloc;
                dead->bytes -= alloc;
            } else {
                *pp = dead->next;
                free(dead);
            }
            break;
        }
    }
    if (seg == -1) {
        /* per-segment bump allocator (segments are append-only) */
        uint64_t *bump = &v->seg_bump;
        while (v->seg_active < (uint64_t)v->wseg_n &&
               (*bump) + alloc > v->wseg_cap) {
            v->seg_active++;
            (*bump) = 0;
        }
        if (v->seg_active < (uint64_t)v->wseg_n && (*bump) + alloc <= v->wseg_cap) {
            seg = (int)v->seg_active;
            off = *bump;
            *bump += alloc;
        } else if (wseg_add(v) == 0) {
            seg = v->wseg_n - 1;
            off = 0;
            v->seg_active = (uint64_t)seg;
            v->seg_bump = alloc;
        } else {
            /* no more segments: evict to fit and retry first-fit */
            while (v->lru_tail) {
                wcache_evict_tail(v);
                for (struct wfree **pp = &v->free_list; *pp; pp = &(*pp)->next) {
                    if ((*pp)->bytes >= alloc) {
                        seg = (*pp)->seg;
                        off = (*pp)->off;
                        struct wfree *dead = *pp;
                        if (dead->bytes >= alloc + v->align) {
                            dead->off += alloc;
                            dead->bytes -= alloc;
                        } else {
                            *pp = dead->next;
                            free(dead);
                        }
                        break;
                    }
                }
                if (seg != -1)
                    break;
            }
        }
    }
    if (seg == -1)
        return -1;
    *seg_out = seg;
    *off_out = off;
    return 0;
}

/* reserve a cache slot for a block without uploading it yet. */
static int wcache_reserve(rv_vk *v, const void *host, uint64_t bytes, int type,
                          uint64_t alloc, int allow_evict, struct wentry **out) {
    if (wseg_init(v) != 0)
        return -1;
    if (alloc > v->wseg_cap || alloc > v->budget) {
        if (v->verbose && v->misses < 8)
            RV_WARN("vulkan: weight block %.1f MiB over segment/budget cap, skipped",
                    bytes / 1048576.0);
        return -1;
    }
    if (allow_evict)
        while (v->used + alloc > v->budget && v->lru_tail)
            wcache_evict_tail(v);
    if (v->used + alloc > v->budget)
        return -1;

    int seg;
    uint64_t off;
    if (wcache_alloc_span(v, alloc, &seg, &off) != 0)
        return -1;

    struct wentry *e = calloc(1, sizeof(*e));
    if (!e)
        return -1;
    e->host = host;
    e->bytes = alloc;
    e->hash = whash(host, bytes);
    e->seg = seg;
    e->dev_off = off;
    e->type = type;
    e->last_use = ++v->lru_clock;
    v->used += alloc;
    lru_push_front(v, e);
    *out = e;
    return 0;
}

/* upload a group of reserved entries with one transfer submission.
 * items/miss_idx/entries have nmiss elements; entries[k] corresponds to
 * items[miss_idx[k]]. */
static int wcache_upload_many(rv_vk *v, const rv_vk_weight *items,
                              const uint32_t *miss_idx,
                              struct wentry *const *entries, uint32_t nmiss) {
    uint64_t total = 0;
    for (uint32_t k = 0; k < nmiss; k++)
        total += entries[k]->bytes;
    if (ensure_stage(v, total) != 0)
        return -1;

    /* lay the host blocks out contiguously in staging, padded to the
     * descriptor/copy alignment */
    memset(v->stage_map, 0, total);
    uint64_t so = 0;
    for (uint32_t k = 0; k < nmiss; k++) {
        const rv_vk_weight *w = &items[miss_idx[k]];
        memcpy((char *)v->stage_map + so, w->host, w->bytes);
        so += entries[k]->bytes;
    }

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(v->cmd, 0);
    VKCHK(vkBeginCommandBuffer(v->cmd, &bi), "begin group upload");
    so = 0;
    for (uint32_t k = 0; k < nmiss; k++) {
        VkBufferCopy rc = {
            .srcOffset = so,
            .dstOffset = entries[k]->dev_off,
            .size = entries[k]->bytes,
        };
        vkCmdCopyBuffer(v->cmd, v->stage_buf, v->wseg[entries[k]->seg].b, 1, &rc);
        so += entries[k]->bytes;
    }
    VKCHK(vkEndCommandBuffer(v->cmd), "end group upload");

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    VKCHK(vkQueueSubmit(v->queue, 1, &si, v->fence), "submit group upload");
    VKCHK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX),
          "wait group upload");
    vkResetFences(v->dev, 1, &v->fence);
    return 0;
}

/* fetch the device span of one weight block, uploading it if new.
 * Returns 0 and fills seg/off on success; -1 if it cannot be cached. */
static int wcache_get(rv_vk *v, const void *host, uint64_t bytes, int type,
                      int *seg_out, uint64_t *off_out) {
    /* Device offsets bound through a storage descriptor must be multiples
     * of minStorageBufferOffsetAlignment. Q8_0 blocks are 34 bytes, so
     * without padding the next block would be misaligned and the GPU
     * would read garbage. Round every allocation up to the alignment. */
    uint64_t alloc = (bytes + v->align - 1) & ~(v->align - 1);
    if (wcache_lookup(v, host, bytes, type, alloc, seg_out, off_out) == 0)
        return 0;
    v->misses++;

    struct wentry *e = NULL;
    if (wcache_reserve(v, host, bytes, type, alloc, 1, &e) != 0)
        return -1;
    if (wcache_upload(v, e->seg, e->dev_off, host, bytes, alloc) != 0) {
        wcache_drop(v, e);
        return -1;
    }
    v->uploads++;
    v->upload_bytes += bytes;
    *seg_out = e->seg;
    *off_out = e->dev_off;
    return 0;
}

int rv_vk_prefetch(rv_vk *v, const rv_vk_weight *items, uint32_t n) {
    if (!v || v->mode == RV_VK_MODE_OFF || !items || n == 0)
        return -1;
    if (wseg_init(v) != 0)
        return -1;

    uint32_t *miss_idx = calloc(n, sizeof(*miss_idx));
    struct wentry **entries = calloc(n, sizeof(*entries));
    if (!miss_idx || !entries) {
        free(miss_idx);
        free(entries);
        return -1;
    }

    uint32_t nmiss = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t alloc = (items[i].bytes + v->align - 1) & ~(v->align - 1);
        if (alloc > v->wseg_cap || alloc > v->budget)
            goto fail;
        int seg;
        uint64_t off;
        if (wcache_lookup(v, items[i].host, items[i].bytes, items[i].type,
                          alloc, &seg, &off) == 0)
            continue;
        v->misses++;
        miss_idx[nmiss] = i;
        total += alloc;
        nmiss++;
    }
    if (nmiss == 0) {
        free(miss_idx);
        free(entries);
        return 0;
    }

    /* A group (layer) larger than the whole cache cannot be batched;
     * let the caller stream it tensor-by-tensor instead. */
    if (total > v->budget)
        goto fail;

    while (v->used + total > v->budget && v->lru_tail)
        wcache_evict_tail(v);
    if (v->used + total > v->budget)
        goto fail;

    uint32_t reserved = 0;
    for (; reserved < nmiss; reserved++) {
        const rv_vk_weight *w = &items[miss_idx[reserved]];
        uint64_t alloc = (w->bytes + v->align - 1) & ~(v->align - 1);
        if (wcache_reserve(v, w->host, w->bytes, w->type, alloc, 0,
                           &entries[reserved]) != 0)
            break;
    }
    if (reserved != nmiss) {
        for (uint32_t k = 0; k < reserved; k++)
            wcache_drop(v, entries[k]);
        goto fail;
    }

    if (wcache_upload_many(v, items, miss_idx, entries, nmiss) != 0) {
        for (uint32_t k = 0; k < nmiss; k++)
            wcache_drop(v, entries[k]);
        goto fail;
    }

    v->uploads += nmiss;
    for (uint32_t k = 0; k < nmiss; k++)
        v->upload_bytes += items[miss_idx[k]].bytes;
    free(miss_idx);
    free(entries);
    return 0;

fail:
    free(miss_idx);
    free(entries);
    return -1;
}

/* --- dispatch ------------------------------------------------------------ */

static VkPipeline pipe_for(rv_vk *v, int type) {
    switch (type) {
    case RV_TENSOR_F32: return v->pipe_f32;
    case RV_TENSOR_F16: return v->pipe_f16;
    case RV_TENSOR_Q8_0: return v->pipe_q8_0;
    case RV_TENSOR_Q4_0: return v->pipe_q4_0;
    case RV_TENSOR_Q4_K: return v->pipe_q4_k;
    case RV_TENSOR_Q5_0: return v->pipe_q5_0;
    case RV_TENSOR_Q6_K: return v->pipe_q6_k;
    case RV_TENSOR_Q4_1: return v->pipe_q4_1;
    case RV_TENSOR_Q5_1: return v->pipe_q5_1;
    case RV_TENSOR_BF16: return v->pipe_bf16;
    case RV_TENSOR_Q2_K: return v->pipe_q2_k;
    case RV_TENSOR_Q3_K: return v->pipe_q3_k;
    case RV_TENSOR_Q5_K: return v->pipe_q5_k;
    default: return VK_NULL_HANDLE;
    }
}

static void write_ds(rv_vk *v, int wseg, uint64_t woff, uint64_t wlen) {
    VkDescriptorBufferInfo wi = {v->wseg[wseg].b, woff, wlen};
    VkDescriptorBufferInfo xi = {v->xbuf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo yi = {v->ybuf, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet ws[3] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->ds, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &wi, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->ds, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &xi, NULL},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, v->ds, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &yi, NULL},
    };
    vkUpdateDescriptorSets(v->dev, 3, ws, 0, NULL);
}

/* row-block bytes for a weight type */
static uint64_t wbytes_for(int type, uint64_t rows, uint64_t cols) {
    switch (type) {
    case RV_TENSOR_F32:  return rows * cols * 4;
    case RV_TENSOR_F16:  return rows * cols * 2;
    case RV_TENSOR_Q8_0: return rows * (cols / 32) * 34;
    case RV_TENSOR_Q4_0: return rows * (cols / 32) * 18;
    case RV_TENSOR_Q4_K: return rows * (cols / 256) * 144;
    case RV_TENSOR_Q5_0: return rows * (cols / 32) * 22;
    case RV_TENSOR_Q6_K: return rows * (cols / 256) * 210;
    case RV_TENSOR_Q4_1: return rows * (cols / 32) * 20;
    case RV_TENSOR_Q5_1: return rows * (cols / 32) * 24;
    case RV_TENSOR_BF16: return rows * cols * 2;
    case RV_TENSOR_Q2_K: return rows * (cols / 256) * 84;
    case RV_TENSOR_Q3_K: return rows * (cols / 256) * 110;
    case RV_TENSOR_Q5_K: return rows * (cols / 256) * 176;
    default: return 0;
    }
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Some kernels parallelise over rows (one workgroup per group of output
 * rows, cooperating along the columns for coalesced weight reads).  The
 * value is the number of rows the workgroup produces; 0 means the
 * generic layout (one invocation per output element). */
#define RV_VK_ROWS_PER_WG 8
#define RV_VK_QK_WARPS 2   /* warps per workgroup in the coalesced shaders */
static int wg_rows(int type) {
    switch (type) {
    case RV_TENSOR_Q4_K:
    case RV_TENSOR_Q5_K:
    case RV_TENSOR_Q6_K:
        return RV_VK_ROWS_PER_WG;
    default:
        return 0;
    }
}

/* Number of workgroups needed to cover `rows` output rows times `nvec`
 * vectors.  Warns once if the device limit would truncate the tail:
 * the 1-D dispatch can only clamp, silently dropping rows, so this at
 * least makes an overlong batch visible instead of wrong. */
static uint32_t dispatch_groups(rv_vk *v, int type, uint64_t rows,
                                uint64_t nvec) {
    uint64_t total = rows * nvec;
    uint64_t groups;
    int wr = wg_rows(type);
    if (wr)
        groups = (((rows + (uint64_t)wr - 1) / (uint64_t)wr) * nvec
                  + RV_VK_QK_WARPS - 1) / RV_VK_QK_WARPS;
    else
        groups = (total + RV_VK_WG_SIZE - 1) / RV_VK_WG_SIZE;
    if (groups == 0)
        groups = 1;
    uint32_t lim = v->props.limits.maxComputeWorkGroupCount[0];
    if (groups > lim) {
        static int warned;
        if (!warned) {
            RV_WARN("vulkan: dispatch needs %llu workgroups, device allows "
                    "%u; truncating (use a smaller prompt batch)",
                    (unsigned long long)groups, lim);
            warned = 1;
        }
        groups = lim;
    }
    return (uint32_t)groups;
}

/* core: dispatch rows [row0,row1) of W(rows x cols) times nvec input
 * vectors. offs = device offset of the W block. out stride = row1-row0
 * per vector. */
static int dispatch_range(rv_vk *v, VkPipeline pipe, int type, int wseg,
                          uint64_t woff, uint64_t wlen, uint64_t cols,
                          uint64_t row0, uint64_t row1, uint64_t nvec) {
    struct { uint32_t cols, row0, row1, nvec; } pc = {
        (uint32_t)cols, (uint32_t)row0, (uint32_t)row1, (uint32_t)nvec,
    };
    write_ds(v, wseg, woff, wlen);

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(v->cmd, 0);
    VKCHK(vkBeginCommandBuffer(v->cmd, &bi), "begin");
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->playout,
                            0, 1, &v->ds, 0, NULL);
    vkCmdPushConstants(v->cmd, v->playout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t groups = dispatch_groups(v, type, row1 - row0, nvec);
    vkCmdDispatch(v->cmd, groups, 1, 1);
    VKCHK(vkEndCommandBuffer(v->cmd), "end");

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    uint64_t t_disp = now_ns();
    VKCHK(vkQueueSubmit(v->queue, 1, &si, v->fence), "submit");
    VKCHK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX), "wait");
    vkResetFences(v->dev, 1, &v->fence);
    uint64_t dt = now_ns() - t_disp;
    v->dispatch_ns += dt;
    v->dispatch_n++;
    if (type >= 0 && type < 16) {
        v->type_ns[type] += dt;
        v->type_n[type]++;
        v->type_bytes[type] += wbytes_for(type, row1 - row0, cols);
    }
    return 0;
}

int rv_vk_matvec_typed(rv_vk *v, int type, const void *W,
                       uint64_t rows, uint64_t cols,
                       const float *x, float *out, uint64_t nvec) {
    if (v->mode == RV_VK_MODE_OFF)
        return -1;
    VkPipeline pipe = pipe_for(v, type);
    if (!pipe)
        return -1;
    if (wg_rows(type) && !v->has_warp32)
        return -1;              /* CPU fallback: see has_warp32 */
    uint64_t wb = wbytes_for(type, rows, cols);
    if (!wb)
        return -1;
    int wseg = 0;
    uint64_t off = 0;
    uint64_t t_look = now_ns();
    if (wcache_get(v, W, wb, type, &wseg, &off) != 0)
        return -1;
    v->lookup_ns += now_ns() - t_look;
    if (ensure_x(v, nvec * cols * 4) || ensure_y(v, nvec * rows * 4))
        return -1;
    uint64_t t_copy = now_ns();
    memcpy(v->xmap, x, nvec * cols * 4);
    v->copy_ns += now_ns() - t_copy;
    if (dispatch_range(v, pipe, type, wseg, off, wb, cols, 0, rows, nvec) != 0)
        return -1;
    t_copy = now_ns();
    memcpy(out, v->ymap, nvec * rows * 4);
    v->copy_ns += now_ns() - t_copy;
    return 0;
}

int rv_vk_matvec(rv_vk *v, const float *W, uint64_t rows, uint64_t cols,
                 const float *x, float *out) {
    return rv_vk_matvec_typed(v, RV_TENSOR_F32, W, rows, cols, x, out, 1);
}

int rv_vk_matvec_many(rv_vk *v, const float *W, uint64_t rows, uint64_t cols,
                      const float *xs, float *outs, uint64_t n) {
    return rv_vk_matvec_typed(v, RV_TENSOR_F32, W, rows, cols, xs, outs, n);
}

/* hybrid: GPU computes rows [0,gsplit), CPU does [gsplit,rows). The GPU
 * half is submitted async, the caller runs its CPU half, then waits.
 * Split into two entry points: begin (submit, returns 0 when there is
 * a GPU part) and end (wait + copy back). */
int rv_vk_matvec_range_begin(rv_vk *v, int type, const void *W,
                             uint64_t rows, uint64_t cols,
                             const float *x, uint64_t nvec,
                             uint64_t row0, uint64_t row1) {
    if (v->mode == RV_VK_MODE_OFF)
        return -1;
    VkPipeline pipe = pipe_for(v, type);
    if (!pipe)
        return -1;
    if (wg_rows(type) && !v->has_warp32)
        return -1;              /* CPU fallback: see has_warp32 */
    uint64_t wb = wbytes_for(type, rows, cols);
    int wseg = 0;
    uint64_t off = 0;
    if (wcache_get(v, W, wb, type, &wseg, &off) != 0)
        return -1;
    if (ensure_x(v, nvec * cols * 4) || ensure_y(v, nvec * rows * 4))
        return -1;
    memcpy(v->xmap, x, nvec * cols * 4);

    /* submit without waiting */
    struct { uint32_t cols, row0, row1, nvec; } pc = {
        (uint32_t)cols, (uint32_t)row0, (uint32_t)row1, (uint32_t)nvec,
    };
    write_ds(v, wseg, off, wb);
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkResetCommandBuffer(v->cmd, 0);
    VKCHK(vkBeginCommandBuffer(v->cmd, &bi), "begin");
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->playout,
                            0, 1, &v->ds, 0, NULL);
    vkCmdPushConstants(v->cmd, v->playout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t groups = dispatch_groups(v, type, row1 - row0, nvec);
    vkCmdDispatch(v->cmd, groups, 1, 1);
    VKCHK(vkEndCommandBuffer(v->cmd), "end");
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    VKCHK(vkQueueSubmit(v->queue, 1, &si, v->fence), "submit");
    return 0;
}

int rv_vk_matvec_range_end(rv_vk *v, float *out, uint64_t out_off,
                           uint64_t row0, uint64_t row1, uint64_t nvec) {
    VKCHK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX), "wait");
    vkResetFences(v->dev, 1, &v->fence);
    /* y layout: per vector, (row1-row0) floats starting at row0 */
    uint64_t span = row1 - row0;
    for (uint64_t k = 0; k < nvec; k++)
        memcpy(out + k * out_off,
               (const float *)((char *)v->ymap + (k * span + (row0 - row0)) * 4),
               span * 4);
    return 0;
}

const char *rv_vk_device_name(const rv_vk *vk) { return vk->props.deviceName; }
