/* rivulet - Vulkan compute backend implementation
 *
 * Weight upload strategy: for each matvec call we copy the weight slice
 * into a big host-visible staging buffer, vkCmdCopyBuffer to a device
 * buffer, dispatch, then read back. On llvmpipe/lavapipe (the CPU
 * "device" used in CI) host-visible == device memory so this is just
 * memcpy; on real GPUs the staging buffer stays mapped and the copy is a
 * DMA. The shader is a flat F32 matvec; one invocation per output row,
 * loop over columns with a strided walk.
 */
#define VK_USE_PLATFORM_XLIB_KHR 0
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#include "rv_vk.h"
#include "rv_log.h"

#include <vulkan/vulkan.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

#define RV_VK_WG_SIZE 256

struct rv_vk {
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkShaderModule shader;
    VkPipelineLayout playout;
    VkPipeline pipeline;
    VkFence fence;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkDescriptorSet ds;

    /* buffers: weights (W), input (x), output (y). W/x are src-side
     * host-visible; y is dst host-visible. We allocate them lazily and
     * grow to fit. */
    VkBuffer wbuf, xbuf, ybuf;
    VkDeviceMemory wmem, xmem, ymem;
    void *wmap, *xmap, *ymap;
    uint64_t wcap, xcap, ycap;

    VkPhysicalDeviceProperties props;
    int verbose;
};

/* --- shader: GLSL matvec, compiled at build time to a SPIR-V array
 * (glslc). Embedded so the binary is self-contained. --- */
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
    case VK_ERROR_OUT_OF_DATE_KHR: return "out of date";
    case VK_SUBOPTIMAL_KHR: return "suboptimal";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "format not supported";
    default: return "unknown vulkan error";
    }
}

/* for functions returning int */
#define VKCHK(x, what)                                                     \
    do {                                                                   \
        VkResult _r = (x);                                                 \
        if (_r != VK_SUCCESS) {                                            \
            RV_ERROR("vulkan: %s: %s", (what), vk_err_str(_r));            \
            return -1;                                                     \
        }                                                                  \
    } while (0)

/* for rv_vk_create, which returns rv_vk* and has a fail: label */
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
            /* prefer queues without graphics (dedicated compute) */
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

static uint32_t host_visible_memtype(rv_vk *v, uint32_t type_bits) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(v->pdev, &mp);
    /* prefer HOST_VISIBLE|HOST_COHERENT|DEVICE_LOCAL (iGPU / llvmpipe) */
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return i;
    /* else first host-visible coherent */
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((type_bits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
            return i;
    return UINT32_MAX;
}

struct buf {
    VkBuffer b;
    VkDeviceMemory m;
    void *map;
};

static int make_buffer(rv_vk *v, uint64_t size, VkBufferUsageFlags usage,
                       struct buf *out) {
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
    /* llvmpipe can report max 1/4 of "device" memory; align up */
    uint64_t sz = (mr.size + mr.alignment - 1) & ~(mr.alignment - 1);
    uint32_t mt = host_visible_memtype(v, mr.memoryTypeBits);
    if (mt == UINT32_MAX) {
        RV_ERROR("vulkan: no host-visible memory type");
        return -1;
    }
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = sz,
        .memoryTypeIndex = mt,
    };
    if (vkAllocateMemory(v->dev, &ai, NULL, &out->m) != VK_SUCCESS) {
        RV_ERROR("vulkan: allocate %" PRIu64 " bytes failed", sz);
        return -1;
    }
    vkBindBufferMemory(v->dev, out->b, out->m, 0);
    if (vkMapMemory(v->dev, out->m, 0, sz, 0, &out->map) != VK_SUCCESS)
        return -1;
    return 0;
}

rv_vk *rv_vk_create(int verbose) {
    rv_vk *v = calloc(1, sizeof(*v));
    v->verbose = verbose;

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
    /* prefer a non-CPU device if any, else llvmpipe */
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

    VkShaderModuleCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = rv_vk_matvec_spv_len,
        .pCode = rv_vk_matvec_spv,
    };    VKCHK_GOTO(vkCreateShaderModule(v->dev, &sci, NULL, &v->shader), "shader module");

    /* pipeline: no descriptors; weights/x/y bound via push constants of
     * buffer device addresses (VK_KHR_buffer_device_address style is
     * 1.2 core; but llvmpipe 1.4 supports it - use physical storage
     * buffers via bufferAddress extension-free path: SPIR-V
     * PhysicalStorageBuffer requires the feature; simpler: use storage
     * buffers with a descriptor set). */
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
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VKCHK_GOTO(vkCreateDescriptorSetLayout(v->dev, &dslci, NULL, &dsl), "dsl");
    static const VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 12, /* rows, cols, n (3 x u32) */
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VKCHK_GOTO(vkCreatePipelineLayout(v->dev, &plci, NULL, &v->playout), "pipeline layout");

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = v->shader,
            .pName = "main",
        },
        .layout = v->playout,
    };
    VKCHK_GOTO(vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &v->pipeline),
           "compute pipeline");

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VKCHK_GOTO(vkCreateFence(v->dev, &fci, NULL, &v->fence), "fence");

    /* descriptor set */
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
    VkDescriptorPool dpool;
    VKCHK_GOTO(vkCreateDescriptorPool(v->dev, &dpci, NULL, &dpool), "descriptor pool");
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    VKCHK_GOTO(vkAllocateDescriptorSets(v->dev, &dsai, &ds), "alloc ds");

    /* pre-size buffers lazily; store ds for later writes - we keep it in
     * the struct via a small extension: reuse pipeline layout only. We
     * stash the descriptor set in an extra field. */
    v->ds = ds;
    v->dsl = dsl;
    v->dpool = dpool;

    if (verbose)
        RV_INFO("vulkan: device '%s' (api %u.%u.%u)", v->props.deviceName,
                VK_VERSION_MAJOR(v->props.apiVersion),
                VK_VERSION_MINOR(v->props.apiVersion),
                VK_VERSION_PATCH(v->props.apiVersion));
    return v;
fail:
    vkDestroyInstance(v->inst, NULL);
    free(v);
    return NULL;
}

void rv_vk_destroy(rv_vk *vk) {
    if (!vk)
        return;
    if (vk->wmap) vkUnmapMemory(vk->dev, vk->wmem);
    if (vk->xmap) vkUnmapMemory(vk->dev, vk->xmem);
    if (vk->ymap) vkUnmapMemory(vk->dev, vk->ymem);
    if (vk->wbuf) vkDestroyBuffer(vk->dev, vk->wbuf, NULL);
    if (vk->xbuf) vkDestroyBuffer(vk->dev, vk->xbuf, NULL);
    if (vk->ybuf) vkDestroyBuffer(vk->dev, vk->ybuf, NULL);
    if (vk->wmem) vkFreeMemory(vk->dev, vk->wmem, NULL);
    if (vk->xmem) vkFreeMemory(vk->dev, vk->xmem, NULL);
    if (vk->ymem) vkFreeMemory(vk->dev, vk->ymem, NULL);
    if (vk->fence) vkDestroyFence(vk->dev, vk->fence, NULL);
    if (vk->pipeline) vkDestroyPipeline(vk->dev, vk->pipeline, NULL);
    if (vk->playout) vkDestroyPipelineLayout(vk->dev, vk->playout, NULL);
    if (vk->shader) vkDestroyShaderModule(vk->dev, vk->shader, NULL);
    if (vk->dpool) vkDestroyDescriptorPool(vk->dev, vk->dpool, NULL);
    if (vk->dsl) vkDestroyDescriptorSetLayout(vk->dev, vk->dsl, NULL);
    if (vk->pool) vkDestroyCommandPool(vk->dev, vk->pool, NULL);
    if (vk->dev) vkDestroyDevice(vk->dev, NULL);
    if (vk->inst) vkDestroyInstance(vk->inst, NULL);
    free(vk);
}

/* grow W buffer; returns 0 ok */
static int ensure_w(rv_vk *v, uint64_t bytes) {
    if (v->wcap >= bytes)
        return 0;
    if (v->wmap) {
        vkUnmapMemory(v->dev, v->wmem);
        vkDestroyBuffer(v->dev, v->wbuf, NULL);
        vkFreeMemory(v->dev, v->wmem, NULL);
        v->wmap = NULL;
    }
    struct buf b;
    if (make_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) != 0)
        return -1;
    v->wbuf = b.b; v->wmem = b.m; v->wmap = b.map; v->wcap = bytes;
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
    if (make_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) != 0)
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
    if (make_buffer(v, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b) != 0)
        return -1;
    v->ybuf = b.b; v->ymem = b.m; v->ymap = b.map; v->ycap = bytes;
    return 0;
}

static void write_ds(rv_vk *v) {
    VkDescriptorBufferInfo wi = {v->wbuf, 0, VK_WHOLE_SIZE};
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

int rv_vk_matvec(rv_vk *v, const float *W, uint64_t rows, uint64_t cols,
                 const float *x, float *out) {
    return rv_vk_matvec_many(v, W, rows, cols, x, out, 1);
}

int rv_vk_matvec_many(rv_vk *v, const float *W, uint64_t rows, uint64_t cols,
                      const float *xs, float *outs, uint64_t n) {
    const uint64_t wbytes = rows * cols * 4;
    const uint64_t xbytes = n * cols * 4;
    const uint64_t ybytes = n * rows * 4;
    if (ensure_w(v, wbytes) || ensure_x(v, xbytes) || ensure_y(v, ybytes))
        return -1;

    /* upload */
    memcpy(v->wmap, W, wbytes);
    memcpy(v->xmap, xs, xbytes);
    write_ds(v);

    /* push constants: rows, cols, n */
    struct { uint32_t rows, cols, n; } pc = {(uint32_t)rows, (uint32_t)cols, (uint32_t)n};

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VKCHK(vkBeginCommandBuffer(v->cmd, &bi), "begin");
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipeline);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->playout,
                            0, 1, &v->ds, 0, NULL);
    vkCmdPushConstants(v->cmd, v->playout,
                       VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    /* dispatch: each invocation computes one (row, vec) dot product;
     * total = rows * n invocations */
    uint64_t total = rows * n;
    uint64_t groups = (total + RV_VK_WG_SIZE - 1) / RV_VK_WG_SIZE;
    if (groups == 0)
        groups = 1;
    vkCmdDispatch(v->cmd, (uint32_t)groups, 1, 1);
    VKCHK(vkEndCommandBuffer(v->cmd), "end");

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &v->cmd,
    };
    VKCHK(vkQueueSubmit(v->queue, 1, &si, v->fence), "submit");
    VKCHK(vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX), "wait");
    vkResetFences(v->dev, 1, &v->fence);

    memcpy(outs, v->ymap, ybytes);
    return 0;
}

const char *rv_vk_device_name(const rv_vk *vk) { return vk->props.deviceName; }
