#include "vk_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define VK_CHECK(x)                                                                 \
    do {                                                                            \
        VkResult _r = (x);                                                          \
        if (_r != VK_SUCCESS) {                                                     \
            std::fprintf(stderr, "VK ERR %d at %s:%d\n", (int)_r, __FILE__, __LINE__); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

static constexpr uint32_t MAX_BATCH = 16;

static inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

struct JsonVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int64_t as_int(int64_t def = 0) const { return type == NUM ? (int64_t)std::llround(num) : def; }
    double as_double(double def = 0.0) const { return type == NUM ? num : def; }
    bool as_bool(bool def = false) const { return type == BOOL ? b : def; }
    std::string as_str(const std::string& def = "") const { return type == STR ? str : def; }
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void ws() {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) ++pos;
    }
    std::string parse_string() {
        ws();
        if (pos >= s.size() || s[pos++] != '"') {
            std::fprintf(stderr, "JSON expected string at %zu\n", pos);
            std::exit(1);
        }
        std::string out;
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\') {
                ++pos;
                if (pos >= s.size()) break;
                char c = s[pos++];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else out.push_back(c);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos < s.size()) ++pos;
        return out;
    }
    JsonVal parse() {
        ws();
        if (pos >= s.size()) return {};
        char c = s[pos];
        if (c == '{') {
            ++pos;
            JsonVal v;
            v.type = JsonVal::OBJ;
            ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return v; }
            while (pos < s.size()) {
                std::string k = parse_string();
                ws();
                if (pos < s.size() && s[pos] == ':') ++pos;
                v.obj[k] = parse();
                ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == '}') { ++pos; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            ++pos;
            JsonVal v;
            v.type = JsonVal::ARR;
            ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return v; }
            while (pos < s.size()) {
                v.arr.push_back(parse());
                ws();
                if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
                if (pos < s.size() && s[pos] == ']') { ++pos; break; }
                break;
            }
            return v;
        }
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::STR;
            v.str = parse_string();
            return v;
        }
        if (c == 't') { pos += 4; JsonVal v; v.type = JsonVal::BOOL; v.b = true; return v; }
        if (c == 'f') { pos += 5; JsonVal v; v.type = JsonVal::BOOL; v.b = false; return v; }
        if (c == 'n') { pos += 4; return {}; }
        size_t start = pos;
        while (pos < s.size() && (std::isdigit((unsigned char)s[pos]) || s[pos] == '-' || s[pos] == '+' ||
               s[pos] == '.' || s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
        }
        JsonVal v;
        v.type = JsonVal::NUM;
        v.num = std::stod(s.substr(start, pos - start));
        return v;
    }
};

static JsonVal parse_json_str(const std::string& s) {
    JsonParser p{s, 0};
    return p.parse();
}

static std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Cannot open file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct ModelConfig {
    uint32_t hidden_size = 640;
    uint32_t intermediate_size = 5120;
    uint32_t num_hidden_layers = 10;
    uint32_t num_attention_heads = 8;
    uint32_t num_key_value_heads = 8;
    uint32_t head_dim = 128;
    uint32_t linear_num_key_heads = 8;
    uint32_t linear_num_value_heads = 8;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 256;
    uint32_t linear_conv_kernel_dim = 4;
    bool linear_allow_neg_eigval = true;
    float embed_scale = 0.0f;
    float embedding_norm_eps = 1e-6f;
    float rms_norm_eps = 1e-6f;
    uint32_t vocab_size = 100352;
    uint32_t eos_token_id = 100257;
    bool tie_word_embeddings = false;
    std::vector<bool> is_linear_layer;

    static ModelConfig load(const std::string& path) {
        JsonVal root = parse_json_str(read_file_str(path));
        ModelConfig c;
        if (auto* v = root.get("hidden_size")) c.hidden_size = (uint32_t)v->as_int();
        if (auto* v = root.get("intermediate_size")) c.intermediate_size = (uint32_t)v->as_int();
        if (auto* v = root.get("num_hidden_layers")) c.num_hidden_layers = (uint32_t)v->as_int();
        if (auto* v = root.get("num_attention_heads")) c.num_attention_heads = (uint32_t)v->as_int();
        if (auto* v = root.get("num_key_value_heads")) c.num_key_value_heads = (uint32_t)v->as_int();
        if (auto* v = root.get("head_dim")) c.head_dim = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_num_key_heads")) c.linear_num_key_heads = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_num_value_heads")) c.linear_num_value_heads = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_key_head_dim")) c.linear_key_head_dim = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_value_head_dim")) c.linear_value_head_dim = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_conv_kernel_dim")) c.linear_conv_kernel_dim = (uint32_t)v->as_int();
        if (auto* v = root.get("linear_allow_neg_eigval")) c.linear_allow_neg_eigval = v->as_bool(true);
        if (auto* v = root.get("embed_scale")) c.embed_scale = (float)v->as_double();
        if (c.embed_scale <= 0.0f) c.embed_scale = std::sqrt((float)c.hidden_size);
        if (auto* v = root.get("embedding_norm_eps")) c.embedding_norm_eps = (float)v->as_double(1e-6);
        if (auto* v = root.get("rms_norm_eps")) c.rms_norm_eps = (float)v->as_double(1e-6);
        if (auto* v = root.get("vocab_size")) c.vocab_size = (uint32_t)v->as_int();
        if (auto* v = root.get("eos_token_id")) c.eos_token_id = (uint32_t)v->as_int(100257);
        if (auto* v = root.get("tie_word_embeddings")) c.tie_word_embeddings = v->as_bool(false);
        if (auto* v = root.get("layer_types")) {
            for (const auto& item : v->arr) {
                c.is_linear_layer.push_back(item.as_str() == "linear_attention");
            }
        }
        if (c.is_linear_layer.size() != c.num_hidden_layers) {
            c.is_linear_layer.resize(c.num_hidden_layers);
            for (uint32_t i = 0; i < c.num_hidden_layers; ++i) c.is_linear_layer[i] = (i % 5 != 4);
        }
        return c;
    }
};

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;
    uint64_t nbytes() const { return off1 - off0; }
};

struct SafetensorsFile {
    int fd = -1;
    size_t file_size = 0;
    const uint8_t* base = nullptr;
    const uint8_t* data = nullptr;
    std::map<std::string, TensorEntry> tensors;

    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            perror("open safetensors");
            std::exit(1);
        }
        struct stat st{};
        fstat(fd, &st);
        file_size = (size_t)st.st_size;
        void* p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            perror("mmap safetensors");
            std::exit(1);
        }
        base = (const uint8_t*)p;
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        data = base + 8 + hlen;
        JsonVal hdr = parse_json_str(std::string((const char*)(base + 8), hlen));
        for (const auto& [k, v] : hdr.obj) {
            if (k == "__metadata__") continue;
            TensorEntry te;
            if (auto* dt = v.get("dtype")) te.dtype = dt->as_str();
            if (auto* sh = v.get("shape")) {
                for (const auto& d : sh->arr) te.shape.push_back(d.as_int());
            }
            if (auto* off = v.get("data_offsets")) {
                te.off0 = (uint64_t)off->arr[0].as_int();
                te.off1 = (uint64_t)off->arr[1].as_int();
            }
            tensors[k] = std::move(te);
        }
    }
    ~SafetensorsFile() {
        if (base) munmap((void*)base, file_size);
        if (fd >= 0) ::close(fd);
    }
};

struct GpuBuf {
    VkBuffer buf = 0;
    VkDeviceMemory mem = 0;
    VkDeviceSize size = 0;
    uint64_t addr = 0;
    void* mapped = nullptr;
};

struct Pipe {
    VkShaderModule mod = 0;
    VkPipelineLayout layout = 0;
    VkPipeline pipe = 0;
};

struct __attribute__((packed)) PCEmbedRMSNorm {
    uint64_t embed_addr, norm_w_addr, out_addr;
    uint32_t token_id, dim;
    float embed_scale, eps;
};
struct __attribute__((packed)) PCEmbedRMSNormBatch {
    uint64_t embed_addr, norm_w_addr, tok_addr, out_addr;
    uint32_t dim;
    float embed_scale, eps;
};
struct __attribute__((packed)) PCRMSNorm {
    uint64_t in_addr, w_addr, out_addr;
    uint32_t dim;
    float eps;
};
struct __attribute__((packed)) PCPostNormResAdd {
    uint64_t src_addr, w_addr, dst_addr;
    uint32_t dim;
    float eps;
};
struct __attribute__((packed)) PCMatvec {
    uint64_t w_addr, x_addr, y_addr;
    uint32_t rows, cols;
};
struct __attribute__((packed)) PCMatBatch {
    uint64_t w_addr, x_addr, y_addr;
    uint32_t rows, cols, batch;
};
struct __attribute__((packed)) PCMatvecSwiglu {
    uint64_t w_gate_addr, w_up_addr, x_addr, out_addr;
    uint32_t rows, cols;
};
struct __attribute__((packed)) PCMatSwigluBatch {
    uint64_t w_gate_addr, w_up_addr, x_addr, out_addr;
    uint32_t rows, cols, batch;
};
struct __attribute__((packed)) PCShortConv {
    uint64_t in_addr, w_addr, state_addr, out_addr;
    uint32_t dim;
};
struct __attribute__((packed)) PCShortConvBatch {
    uint64_t in_addr, w_addr, state_addr, out_addr;
    uint32_t dim, batch, write_state;
};
struct __attribute__((packed)) PCGdnBatch {
    uint64_t q_addr, k_addr, v_addr, a_addr, b_addr, A_log_addr, dt_bias_addr, state_addr, out_addr;
    uint32_t num_k_heads, num_v_heads, head_k_dim, head_v_dim, allow_neg_eigval, batch, write_state;
};
struct __attribute__((packed)) PCRMSNormGated {
    uint64_t in_addr, gate_addr, w_addr, out_addr;
    uint32_t dim;
    float eps;
};
struct __attribute__((packed)) PCKVStore {
    uint64_t k_in_addr, v_in_addr, k_cache_addr, v_cache_addr;
    uint32_t pos, num_kv_heads, head_dim;
};
struct __attribute__((packed)) PCAttnDecode {
    uint64_t q_addr, k_cache_addr, v_cache_addr, gate_addr, out_addr;
    uint32_t pos, num_q_heads, num_kv_heads, head_dim, start_t;
};
struct __attribute__((packed)) PCArgmax1 {
    uint64_t logits_addr, part_val_addr, part_idx_addr;
    uint32_t n;
};
struct __attribute__((packed)) PCArgmax2 {
    uint64_t part_val_addr, part_idx_addr, out_idx_addr;
    uint32_t n;
};

struct VkCtx {
    VkInstance inst = nullptr;
    VkPhysicalDevice phys = nullptr;
    VkDevice dev = nullptr;
    VkQueue queue = nullptr;
    uint32_t qfam = 0;
    VkCommandPool cmdp = 0;
    VkCommandBuffer cb = 0;
    VkFence fence = 0;
    VkQueryPool qp = 0;
    float ts_period_ns = 1.0f;
    VkPhysicalDeviceMemoryProperties mp{};
    std::string dev_name;

    Pipe p_embed, p_embed_b, p_rmsnorm, p_post_res, p_post_res_b;
    Pipe p_matvec, p_mat_b, p_matvec_swiglu, p_mat_swiglu_b;
    Pipe p_sconv, p_sconv_b, p_gdn_b, p_norm_gated;
    Pipe p_kv_store, p_kv_store_b, p_attn, p_attn_b;
    Pipe p_argmax1, p_argmax2;

    void init(const std::string& shader_dir) {
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "olmicro_vk", 1, "olmicro_vk", 1,
                             VK_MAKE_API_VERSION(0, 1, 3, 0)};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

        uint32_t nd = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &nd, nullptr));
        if (nd == 0) {
            std::fprintf(stderr, "No Vulkan physical devices found\n");
            std::exit(1);
        }
        std::vector<VkPhysicalDevice> devs(nd);
        VK_CHECK(vkEnumeratePhysicalDevices(inst, &nd, devs.data()));
        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == 2) {
                phys = d;
                dev_name = p.deviceName;
                ts_period_ns = p.limits.timestampPeriod;
                break;
            }
        }
        if (dev_name.empty()) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(phys, &p);
            dev_name = p.deviceName;
            ts_period_ns = p.limits.timestampPeriod;
        }
        vkGetPhysicalDeviceMemoryProperties(phys, &mp);

        uint32_t nqf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfs.data());
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfam = i;
                break;
            }
        }

        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
        vkGetPhysicalDeviceFeatures2(phys, &f2);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qfam, 1, &prio};

        VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        en12.bufferDeviceAddress = VK_TRUE;
        en12.scalarBlockLayout = f12.scalarBlockLayout;
        en12.vulkanMemoryModel = f12.vulkanMemoryModel;
        en12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
        VkPhysicalDeviceVulkan11Features en11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &en12};
        en11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;

        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &en11, 0, 1, &qci, 0, nullptr, 0, nullptr, &f2.features};
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
        vkGetDeviceQueue(dev, qfam, 0, &queue);

        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                     VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qfam};
        VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &cmdp));
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cmdp,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2048, 0};
        VK_CHECK(vkCreateQueryPool(dev, &qpci, nullptr, &qp));

        p_embed         = load_pipe(shader_dir + "/embed_rmsnorm.spv", sizeof(PCEmbedRMSNorm));
        p_embed_b       = load_pipe(shader_dir + "/embed_rmsnorm_batch.spv", sizeof(PCEmbedRMSNormBatch));
        p_rmsnorm       = load_pipe(shader_dir + "/rmsnorm.spv", sizeof(PCRMSNorm));
        p_post_res      = load_pipe(shader_dir + "/post_norm_resadd.spv", sizeof(PCPostNormResAdd));
        p_post_res_b    = load_pipe(shader_dir + "/post_norm_resadd_batch.spv", sizeof(PCPostNormResAdd));
        p_matvec        = load_pipe(shader_dir + "/matvec_bf16.spv", sizeof(PCMatvec));
        p_mat_b         = load_pipe(shader_dir + "/mat_bf16_batch.spv", sizeof(PCMatBatch));
        p_matvec_swiglu = load_pipe(shader_dir + "/matvec_swiglu_bf16.spv", sizeof(PCMatvecSwiglu));
        p_mat_swiglu_b  = load_pipe(shader_dir + "/mat_swiglu_bf16_batch.spv", sizeof(PCMatSwigluBatch));
        p_sconv         = load_pipe(shader_dir + "/short_conv_step.spv", sizeof(PCShortConv));
        p_sconv_b       = load_pipe(shader_dir + "/short_conv_batch.spv", sizeof(PCShortConvBatch));
        p_gdn_b         = load_pipe(shader_dir + "/gdn_batch.spv", sizeof(PCGdnBatch));
        p_norm_gated    = load_pipe(shader_dir + "/rmsnorm_gated.spv", sizeof(PCRMSNormGated));
        p_kv_store      = load_pipe(shader_dir + "/kv_store.spv", sizeof(PCKVStore));
        p_kv_store_b    = load_pipe(shader_dir + "/kv_store_batch.spv", sizeof(PCKVStore));
        p_attn          = load_pipe(shader_dir + "/attn_decode.spv", sizeof(PCAttnDecode));
        p_attn_b        = load_pipe(shader_dir + "/attn_verify_batch.spv", sizeof(PCAttnDecode));
        p_argmax1       = load_pipe(shader_dir + "/argmax_stage1.spv", sizeof(PCArgmax1));
        p_argmax2       = load_pipe(shader_dir + "/argmax_stage2.spv", sizeof(PCArgmax2));
    }

    int find_mem_opt(uint32_t bits, VkFlags req) {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return (int)i;
        }
        return -1;
    }

    uint32_t find_mem(uint32_t bits, VkFlags req) {
        int idx = find_mem_opt(bits, req);
        if (idx < 0) {
            std::fprintf(stderr, "No matching Vulkan memory type for bits=%u req=%u\n", bits, req);
            std::exit(1);
        }
        return (uint32_t)idx;
    }

    GpuBuf alloc(VkDeviceSize sz, VkFlags mem_flags, bool map_it = false, bool prefer_cached = false) {
        GpuBuf g{};
        g.size = align_up(std::max<VkDeviceSize>(sz, 16), 16);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, g.size,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &g.buf));
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(dev, g.buf, &mr);
        int mem_idx = -1;
        if (prefer_cached) {
            mem_idx = find_mem_opt(mr.memoryTypeBits, mem_flags | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
        if (mem_idx < 0) mem_idx = (int)find_mem(mr.memoryTypeBits, mem_flags);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, (uint32_t)mem_idx};
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &g.mem));
        VK_CHECK(vkBindBufferMemory(dev, g.buf, g.mem, 0));
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, g.buf};
        g.addr = vkGetBufferDeviceAddress(dev, &bdai);
        if (map_it) VK_CHECK(vkMapMemory(dev, g.mem, 0, g.size, 0, &g.mapped));
        return g;
    }

    void free_buf(GpuBuf& g) {
        if (g.mapped) vkUnmapMemory(dev, g.mem);
        if (g.buf) vkDestroyBuffer(dev, g.buf, nullptr);
        if (g.mem) vkFreeMemory(dev, g.mem, nullptr);
        g = {};
    }

    Pipe load_pipe(const std::string& spv_path, uint32_t push_size) {
        std::ifstream f(spv_path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::fprintf(stderr, "Cannot open shader %s\n", spv_path.c_str());
            std::exit(1);
        }
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint32_t> code(sz / 4);
        f.read((char*)code.data(), sz);
        Pipe p{};
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sz, code.data()};
        VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &p.mod));
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &p.layout));
        VkPipelineShaderStageCreateInfo ssci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                             VK_SHADER_STAGE_COMPUTE_BIT, p.mod, "main", nullptr};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0, ssci, p.layout, 0, 0};
        VK_CHECK(vkCreateComputePipelines(dev, 0, 1, &cpci, nullptr, &p.pipe));
        return p;
    }

    void barrier(VkFlags src_acc = VK_ACCESS_SHADER_WRITE_BIT, VkFlags dst_acc = VK_ACCESS_SHADER_READ_BIT,
                 VkFlags src_stg = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VkFlags dst_stg = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_acc, dst_acc};
        vkCmdPipelineBarrier(cb, src_stg, dst_stg, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void begin() {
        VK_CHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    }

    void submit_and_wait() {
        VK_CHECK(vkEndCommandBuffer(cb));
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &cb, 0, nullptr};
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ULL));
    }

    void ts_reset(uint32_t count) { vkCmdResetQueryPool(cb, qp, 0, count); }
    void ts_mark(uint32_t idx, VkFlags stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
        vkCmdWriteTimestamp(cb, stage, qp, idx);
    }

    template <typename PC>
    void dispatch(const Pipe& p, const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PC), &pc);
        vkCmdDispatch(cb, gx, gy, gz);
    }
};

struct LayerAddrs {
    bool is_linear = true;
    uint64_t input_ln = 0, post_attn_ln = 0, ffn_ln = 0, post_ffn_ln = 0;
    uint64_t gate_proj = 0, up_proj = 0, down_proj = 0;
    uint64_t lin_q_proj = 0, lin_k_proj = 0, lin_v_proj = 0, lin_a_proj = 0, lin_b_proj = 0, lin_g_proj = 0, lin_o_proj = 0;
    uint64_t lin_q_conv = 0, lin_k_conv = 0, lin_v_conv = 0, lin_A_log = 0, lin_dt_bias = 0, lin_o_norm = 0;
    uint64_t st_conv_q = 0, st_conv_k = 0, st_conv_v = 0, st_gdn = 0;
    // Saved inputs for deferred speculative state commit (per linear layer, MAX_BATCH slots)
    uint64_t sv_q = 0, sv_k = 0, sv_v = 0, sv_q_conv = 0, sv_k_conv = 0, sv_v_conv = 0, sv_a = 0, sv_b = 0;
    uint64_t attn_q_proj = 0, attn_k_proj = 0, attn_v_proj = 0, attn_o_proj = 0, attn_gate = 0;
    uint64_t attn_q_norm = 0, attn_k_norm = 0;
    uint64_t st_k_cache = 0, st_v_cache = 0;
};

struct AttentionMute {
    int32_t layer = -1;
    uint32_t from = 0, until = 0;

    int32_t layer_at(uint32_t pos) const {
        return pos >= from && pos < until ? layer : -1;
    }

    // An explicit layer of -1 can use the same batch boundaries for a sham run.
    size_t prefill_limit(size_t pos, size_t limit) const {
        if (pos < from) return std::min<size_t>(limit, from);
        if (pos < until) return std::min<size_t>(limit, until);
        return limit;
    }
};

struct OlmicroEngine {
    ModelConfig cfg;
    VkCtx* vk = nullptr;
    uint32_t max_ctx = 4096;
    uint64_t total_weight_bytes = 0;
    uint64_t linear_state_bytes = 0;

    std::vector<GpuBuf> weight_chunks;
    GpuBuf buf_state, buf_scratch, buf_spec_save, buf_readback, buf_tok_stage;
    std::vector<GpuBuf> draft_snaps;
    uint64_t w_embed = 0, w_embed_norm = 0, w_norm = 0, w_lm_head = 0;
    std::vector<LayerAddrs> layers;

    uint64_t s_tok_ids = 0;
    uint64_t s_x = 0, s_x_norm = 0, s_q = 0, s_k = 0, s_v = 0;
    uint64_t s_q_conv = 0, s_k_conv = 0, s_v_conv = 0;
    uint64_t s_a = 0, s_b = 0, s_g = 0, s_attn_out = 0, s_attn_norm = 0;
    uint64_t s_proj_out = 0, s_mlp_act = 0, s_logits = 0;
    uint64_t s_arg_val = 0, s_arg_idx = 0, s_arg_out = 0;
    uint64_t s_a_log_dump = 0;
    std::vector<std::vector<float>> host_A_log, host_dt_bias;
    std::vector<uint32_t> linear_layer_indices;
    int32_t ablate_attn_layer = -1;
    AttentionMute mute;
    uint32_t attn_window = 0;
    uint32_t attn_window_from = 0;
    bool capture_gdn_a = false;

    const char* configure_attention_mute(const JsonVal& req, bool speculative) {
        mute = {};
        const JsonVal* layer = req.get("mute_attn_layer");
        const JsonVal* from = req.get("mute_attn_from");
        const JsonVal* until = req.get("mute_attn_until");
        if (!layer) {
            return from || until ? "mute bounds require mute_attn_layer" : nullptr;
        }
        auto integer_in_range = [](const JsonVal& v, double low, double high) {
            return v.type == JsonVal::NUM && v.num >= low && v.num <= high && std::floor(v.num) == v.num;
        };
        if (!integer_in_range(*layer, -1, (double)layers.size() - 1)) {
            return "mute_attn_layer must be -1 or an in-range full-attention layer index";
        }
        int32_t idx = (int32_t)layer->num;
        if (idx >= 0 && layers[idx].is_linear) return "mute_attn_layer must be a full-attention layer";
        if (idx >= 0 && idx == ablate_attn_layer) return "cannot mute and ablate the same attention layer";
        if ((from && !integer_in_range(*from, 0, max_ctx)) || (until && !integer_in_range(*until, 0, max_ctx))) {
            return "mute bounds must be integer positions between 0 and max_ctx inclusive";
        }
        uint32_t start = from ? (uint32_t)from->num : 0;
        uint32_t end = until ? (uint32_t)until->num : max_ctx;
        if (start > end) return "mute_attn_from exceeds mute_attn_until";
        if (idx >= 0 && start < end && speculative) return "attention muting requires non-speculative decoding";
        mute = {idx, start, end};
        return nullptr;
    }

    void init(VkCtx& ctx, const std::string& model_dir, uint32_t max_ctx_len, uint32_t num_draft_snaps = 0) {
        vk = &ctx;
        max_ctx = max_ctx_len;
        cfg = ModelConfig::load(model_dir + "/config.json");

        SafetensorsFile st;
        st.open(model_dir + "/model.safetensors");

        constexpr uint64_t MAX_CHUNK = 1024ULL * 1024ULL * 1024ULL;
        struct ChunkPlan {
            uint64_t size = 0;
            std::vector<std::pair<std::string, uint64_t>> items;
        };
        std::vector<ChunkPlan> plans(1);
        for (const auto& [name, te] : st.tensors) {
            if (te.dtype != "BF16") {
                std::fprintf(stderr, "Unexpected dtype %s for %s\n", te.dtype.c_str(), name.c_str());
                std::exit(1);
            }
            uint64_t sz = align_up(te.nbytes(), 16);
            if (plans.back().size > 0 && plans.back().size + sz > MAX_CHUNK) {
                plans.emplace_back();
            }
            plans.back().items.push_back({name, plans.back().size});
            plans.back().size += sz;
            total_weight_bytes += sz;
        }

        uint64_t max_stage = 0;
        for (const auto& cp : plans) max_stage = std::max(max_stage, cp.size);
        GpuBuf staging = vk->alloc(max_stage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
        std::map<std::string, uint64_t> dev_addrs;

        for (const auto& cp : plans) {
            GpuBuf chunk = vk->alloc(cp.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            for (const auto& [name, off] : cp.items) {
                const auto& te = st.tensors[name];
                std::memcpy((uint8_t*)staging.mapped + off, st.data + te.off0, te.nbytes());
                dev_addrs[name] = chunk.addr + off;
            }
            vk->begin();
            VkBufferCopy bcp{0, 0, cp.size};
            vkCmdCopyBuffer(vk->cb, staging.buf, chunk.buf, 1, &bcp);
            vk->submit_and_wait();
            weight_chunks.push_back(chunk);
        }
        vk->free_buf(staging);

        auto bf16_to_f32 = [](uint16_t b) -> float {
            uint32_t u = ((uint32_t)b) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };
        auto read_bf16_vec = [&](const std::string& name) -> std::vector<float> {
            const auto& te = st.tensors.at(name);
            size_t n = (size_t)(te.nbytes() / 2);
            std::vector<float> out(n);
            const uint16_t* p = (const uint16_t*)(st.data + te.off0);
            for (size_t j = 0; j < n; ++j) out[j] = bf16_to_f32(p[j]);
            return out;
        };
        auto waddr = [&](const std::string& name) -> uint64_t {
            auto it = dev_addrs.find(name);
            if (it == dev_addrs.end()) {
                std::fprintf(stderr, "Missing tensor: %s\n", name.c_str());
                std::exit(1);
            }
            return it->second;
        };

        w_embed = waddr("model.embed_tokens.weight");
        w_embed_norm = waddr("model.embed_norm.weight");
        w_norm = waddr("model.norm.weight");
        w_lm_head = cfg.tie_word_embeddings ? w_embed : waddr("lm_head.weight");

        uint32_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        uint32_t val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        uint32_t conv_hist = cfg.linear_conv_kernel_dim - 1;
        uint64_t kv_bytes = (uint64_t)max_ctx * cfg.num_key_value_heads * cfg.head_dim * 4ULL;

        layers.resize(cfg.num_hidden_layers);
        uint64_t st_off = 0;
        uint64_t sv_off = 0;
        // Pack ALL linear states first in buf_state so draft snapshot/restore is a single contiguous copy
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string pfx = "model.layers." + std::to_string(i) + ".";
            LayerAddrs& L = layers[i];
            L.is_linear = cfg.is_linear_layer[i];
            L.input_ln = waddr(pfx + "input_layernorm.weight");
            L.post_attn_ln = waddr(pfx + "post_attention_layernorm.weight");
            L.ffn_ln = waddr(pfx + "ffn_layernorm.weight");
            L.post_ffn_ln = waddr(pfx + "post_feedforward_layernorm.weight");
            L.gate_proj = waddr(pfx + "mlp.gate_proj.weight");
            L.up_proj = waddr(pfx + "mlp.up_proj.weight");
            L.down_proj = waddr(pfx + "mlp.down_proj.weight");

            if (L.is_linear) {
                std::string lp = pfx + "linear_attn.";
                L.lin_q_proj = waddr(lp + "q_proj.weight");
                L.lin_k_proj = waddr(lp + "k_proj.weight");
                L.lin_v_proj = waddr(lp + "v_proj.weight");
                L.lin_a_proj = waddr(lp + "a_proj.weight");
                L.lin_b_proj = waddr(lp + "b_proj.weight");
                L.lin_g_proj = waddr(lp + "g_proj.weight");
                L.lin_o_proj = waddr(lp + "o_proj.weight");
                L.lin_q_conv = waddr(lp + "q_conv1d.weight");
                L.lin_k_conv = waddr(lp + "k_conv1d.weight");
                L.lin_v_conv = waddr(lp + "v_conv1d.weight");
                L.lin_A_log  = waddr(lp + "A_log");
                L.lin_dt_bias = waddr(lp + "dt_bias");
                linear_layer_indices.push_back(i);
                host_A_log.push_back(read_bf16_vec(lp + "A_log"));
                host_dt_bias.push_back(read_bf16_vec(lp + "dt_bias"));
                L.lin_o_norm = waddr(lp + "o_norm.weight");

                L.st_conv_q = st_off; st_off += align_up((uint64_t)key_dim * conv_hist * 4ULL, 64);
                L.st_conv_k = st_off; st_off += align_up((uint64_t)key_dim * conv_hist * 4ULL, 64);
                L.st_conv_v = st_off; st_off += align_up((uint64_t)val_dim * conv_hist * 4ULL, 64);
                uint64_t gdn_sz = (uint64_t)cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4ULL;
                L.st_gdn = st_off; st_off += align_up(gdn_sz, 64);

                L.sv_q      = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * key_dim * 4ULL, 64);
                L.sv_k      = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * key_dim * 4ULL, 64);
                L.sv_v      = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * val_dim * 4ULL, 64);
                L.sv_q_conv = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * key_dim * 4ULL, 64);
                L.sv_k_conv = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * key_dim * 4ULL, 64);
                L.sv_v_conv = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * val_dim * 4ULL, 64);
                L.sv_a      = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * cfg.linear_num_value_heads * 4ULL, 64);
                L.sv_b      = sv_off; sv_off += align_up((uint64_t)MAX_BATCH * cfg.linear_num_value_heads * 4ULL, 64);
            }
        }
        linear_state_bytes = st_off;
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            LayerAddrs& L = layers[i];
            if (!L.is_linear) {
                std::string ap = "model.layers." + std::to_string(i) + ".self_attn.";
                L.attn_q_proj = waddr(ap + "q_proj.weight");
                L.attn_k_proj = waddr(ap + "k_proj.weight");
                L.attn_v_proj = waddr(ap + "v_proj.weight");
                L.attn_o_proj = waddr(ap + "o_proj.weight");
                L.attn_gate   = waddr(ap + "attn_gate.weight");
                L.attn_q_norm = waddr(ap + "q_norm.weight");
                L.attn_k_norm = waddr(ap + "k_norm.weight");
                L.st_k_cache = st_off; st_off += align_up(kv_bytes, 64);
                L.st_v_cache = st_off; st_off += align_up(kv_bytes, 64);
            }
        }
        buf_state = vk->alloc(st_off, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        buf_spec_save = vk->alloc(std::max<uint64_t>(sv_off, 64), VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (auto& L : layers) {
            if (L.is_linear) {
                L.st_conv_q += buf_state.addr;
                L.st_conv_k += buf_state.addr;
                L.st_conv_v += buf_state.addr;
                L.st_gdn    += buf_state.addr;
                L.sv_q      += buf_spec_save.addr;
                L.sv_k      += buf_spec_save.addr;
                L.sv_v      += buf_spec_save.addr;
                L.sv_q_conv += buf_spec_save.addr;
                L.sv_k_conv += buf_spec_save.addr;
                L.sv_v_conv += buf_spec_save.addr;
                L.sv_a      += buf_spec_save.addr;
                L.sv_b      += buf_spec_save.addr;
            } else {
                L.st_k_cache += buf_state.addr;
                L.st_v_cache += buf_state.addr;
            }
        }

        for (uint32_t s = 0; s < num_draft_snaps; ++s) {
            draft_snaps.push_back(vk->alloc(linear_state_bytes, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        }

        uint64_t sc_off = 0;
        auto sc_alloc = [&](uint64_t elems) -> uint64_t {
            uint64_t off = sc_off;
            sc_off += align_up(elems * 4ULL, 64);
            return off;
        };
        uint32_t attn_q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t attn_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t q_max = std::max(key_dim, attn_q_dim);
        uint32_t k_max = std::max(key_dim, attn_kv_dim);
        uint32_t v_max = std::max(val_dim, attn_kv_dim);
        uint32_t g_max = std::max(val_dim, attn_q_dim);

        s_tok_ids   = sc_alloc(MAX_BATCH);
        s_x         = sc_alloc(MAX_BATCH * cfg.hidden_size);
        s_x_norm    = sc_alloc(MAX_BATCH * cfg.hidden_size);
        s_q         = sc_alloc(MAX_BATCH * q_max);
        s_k         = sc_alloc(MAX_BATCH * k_max);
        s_v         = sc_alloc(MAX_BATCH * v_max);
        s_q_conv    = sc_alloc(MAX_BATCH * q_max);
        s_k_conv    = sc_alloc(MAX_BATCH * k_max);
        s_v_conv    = sc_alloc(MAX_BATCH * val_dim);
        s_a         = sc_alloc(MAX_BATCH * cfg.linear_num_value_heads);
        s_b         = sc_alloc(MAX_BATCH * cfg.linear_num_value_heads);
        s_g         = sc_alloc(MAX_BATCH * g_max);
        s_attn_out  = sc_alloc(MAX_BATCH * g_max);
        s_attn_norm = sc_alloc(MAX_BATCH * val_dim);
        s_proj_out  = sc_alloc(MAX_BATCH * cfg.hidden_size);
        s_mlp_act   = sc_alloc(MAX_BATCH * cfg.intermediate_size);
        s_logits    = sc_alloc(MAX_BATCH * cfg.vocab_size);
        s_arg_val   = sc_alloc(MAX_BATCH * 128);
        s_arg_idx   = sc_alloc(MAX_BATCH * 128);
        s_arg_out   = sc_alloc(MAX_BATCH);
        s_a_log_dump = sc_alloc(std::max<uint64_t>(1, cfg.num_hidden_layers * cfg.linear_num_value_heads));

        buf_scratch = vk->alloc(sc_off, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto add_base = [&](uint64_t& p) { p += buf_scratch.addr; };
        add_base(s_tok_ids);
        add_base(s_x); add_base(s_x_norm); add_base(s_q); add_base(s_k); add_base(s_v);
        add_base(s_q_conv); add_base(s_k_conv); add_base(s_v_conv);
        add_base(s_a); add_base(s_b); add_base(s_g); add_base(s_attn_out); add_base(s_attn_norm);
        add_base(s_proj_out); add_base(s_mlp_act); add_base(s_logits);
        add_base(s_arg_val); add_base(s_arg_idx); add_base(s_arg_out); add_base(s_a_log_dump);

        buf_readback = vk->alloc((uint64_t)cfg.vocab_size * 4ULL,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, true);
        buf_tok_stage = vk->alloc(MAX_BATCH * 4ULL,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true, true);

        reset_state();
        std::fprintf(stderr, "[olmicro_vk] device=%s chunks=%zu weights=%.1f MiB state=%.1f MiB scratch=%.1f MiB\n",
                     vk->dev_name.c_str(), weight_chunks.size(), total_weight_bytes / (1024.0 * 1024.0),
                     (st_off + sv_off + num_draft_snaps * linear_state_bytes) / (1024.0 * 1024.0),
                     sc_off / (1024.0 * 1024.0));
    }

    void wipe_linear_state() {
        vk->begin();
        vkCmdFillBuffer(vk->cb, buf_state.buf, 0, linear_state_bytes, 0);
        vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk->submit_and_wait();
    }


    void read_last_a(std::vector<float>& out) {
        size_t n = linear_layer_indices.size() * cfg.linear_num_value_heads;
        out.resize(n);
        vk->begin();
        VkBufferCopy cp{s_a_log_dump - buf_scratch.addr, 0, n * 4ULL};
        vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_readback.buf, 1, &cp);
        vk->submit_and_wait();
        std::memcpy(out.data(), buf_readback.mapped, n * 4ULL);
    }

    void reset_state() {
        vk->begin();
        vkCmdFillBuffer(vk->cb, buf_state.buf, 0, buf_state.size, 0);
        vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk->submit_and_wait();
    }

    void record_single_layers(uint32_t pos) {
        const int32_t muted_layer = mute.layer_at(pos);
        uint32_t H = cfg.hidden_size;
        uint32_t I = cfg.intermediate_size;
        uint32_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        uint32_t val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        uint32_t attn_q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t attn_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t gdn_tiles = (cfg.linear_value_head_dim + 31u) / 32u;
        uint32_t lin_idx = 0;

        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerAddrs& L = layers[i];
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.input_ln, s_x_norm, H, cfg.rms_norm_eps}, 1);
            vk->barrier();

            if (L.is_linear) {
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_q_proj, s_x_norm, s_q, key_dim, H}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_k_proj, s_x_norm, s_k, key_dim, H}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_v_proj, s_x_norm, s_v, val_dim, H}, (val_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_a_proj, s_x_norm, s_a, cfg.linear_num_value_heads, H}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_b_proj, s_x_norm, s_b, cfg.linear_num_value_heads, H}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_g_proj, s_x_norm, s_g, val_dim, H}, (val_dim + 7) / 8);
                vk->barrier();
                if (capture_gdn_a) {
                    vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferCopy acp{s_a - buf_scratch.addr,
                                     (s_a_log_dump - buf_scratch.addr) + (uint64_t)lin_idx * cfg.linear_num_value_heads * 4ULL,
                                     (uint64_t)cfg.linear_num_value_heads * 4ULL};
                    vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_scratch.buf, 1, &acp);
                    vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }
                ++lin_idx;

                vk->dispatch(vk->p_sconv, PCShortConv{s_q, L.lin_q_conv, L.st_conv_q, s_q_conv, key_dim}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv, PCShortConv{s_k, L.lin_k_conv, L.st_conv_k, s_k_conv, key_dim}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv, PCShortConv{s_v, L.lin_v_conv, L.st_conv_v, s_v_conv, val_dim}, (val_dim + 255) / 256);
                vk->barrier();

                vk->dispatch(vk->p_gdn_b, PCGdnBatch{s_q_conv, s_k_conv, s_v_conv, s_a, s_b, L.lin_A_log, L.lin_dt_bias, L.st_gdn, s_attn_out,
                                                     cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                                     cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                                     cfg.linear_allow_neg_eigval ? 1u : 0u, 1u, 1u},
                             cfg.linear_num_value_heads * gdn_tiles);
                vk->barrier();

                vk->dispatch(vk->p_norm_gated, PCRMSNormGated{s_attn_out, s_g, L.lin_o_norm, s_attn_norm, cfg.linear_value_head_dim, 1e-5f},
                             cfg.linear_num_value_heads);
                vk->barrier();

                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_o_proj, s_attn_norm, s_proj_out, H, val_dim}, (H + 7) / 8);
                vk->barrier();
            } else if ((int32_t)i != ablate_attn_layer) {
                uint32_t st_t = (attn_window > 0 && pos >= attn_window_from && pos + 1 > attn_window)
                                ? (pos + 1 - attn_window) : 0u;
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_q_proj, s_x_norm, s_q, attn_q_dim, H}, (attn_q_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_k_proj, s_x_norm, s_k, attn_kv_dim, H}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_v_proj, s_x_norm, s_v, attn_kv_dim, H}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_gate,   s_x_norm, s_g, attn_q_dim, H}, (attn_q_dim + 7) / 8);
                vk->barrier();

                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_q, L.attn_q_norm, s_q_conv, cfg.head_dim, cfg.rms_norm_eps}, cfg.num_attention_heads);
                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_k, L.attn_k_norm, s_k_conv, cfg.head_dim, cfg.rms_norm_eps}, cfg.num_key_value_heads);
                vk->barrier();

                vk->dispatch(vk->p_kv_store, PCKVStore{s_k_conv, s_v, L.st_k_cache, L.st_v_cache, pos, cfg.num_key_value_heads, cfg.head_dim},
                             cfg.num_key_value_heads);
                vk->barrier();

                vk->dispatch(vk->p_attn, PCAttnDecode{s_q_conv, L.st_k_cache, L.st_v_cache, s_g, s_attn_out, pos,
                                                      cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, st_t},
                             cfg.num_attention_heads);
                vk->barrier();

                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_o_proj, s_attn_out, s_proj_out, H, attn_q_dim}, (H + 7) / 8);
                vk->barrier();
            }

            if (L.is_linear || ((int32_t)i != ablate_attn_layer && (int32_t)i != muted_layer)) {
                vk->dispatch(vk->p_post_res, PCPostNormResAdd{s_proj_out, L.post_attn_ln, s_x, H, cfg.rms_norm_eps}, 1);
                vk->barrier();
            }

            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.ffn_ln, s_x_norm, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            vk->dispatch(vk->p_matvec_swiglu, PCMatvecSwiglu{L.gate_proj, L.up_proj, s_x_norm, s_mlp_act, I, H}, (I + 7) / 8);
            vk->barrier();
            vk->dispatch(vk->p_matvec, PCMatvec{L.down_proj, s_mlp_act, s_proj_out, H, I}, (H + 7) / 8);
            vk->barrier();
            vk->dispatch(vk->p_post_res, PCPostNormResAdd{s_proj_out, L.post_ffn_ln, s_x, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
        }
    }

    const float* forward_token(uint32_t token_id, uint32_t pos, bool compute_logits) {
        if (pos >= max_ctx) { std::fprintf(stderr, "Context overflow\n"); std::exit(1); }
        uint32_t H = cfg.hidden_size;
        vk->begin();
        vk->dispatch(vk->p_embed, PCEmbedRMSNorm{w_embed, w_embed_norm, s_x, token_id, H, cfg.embed_scale, cfg.embedding_norm_eps}, 1);
        vk->barrier();
        record_single_layers(pos);
        if (compute_logits) {
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, w_norm, s_x_norm, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            vk->dispatch(vk->p_matvec, PCMatvec{w_lm_head, s_x_norm, s_logits, cfg.vocab_size, H}, (cfg.vocab_size + 7) / 8);
            vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferCopy cp{s_logits - buf_scratch.addr, 0, (uint64_t)cfg.vocab_size * 4ULL};
            vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_readback.buf, 1, &cp);
        }
        vk->submit_and_wait();
        return compute_logits ? (const float*)buf_readback.mapped : nullptr;
    }

    uint32_t forward_token_greedy(uint32_t token_id, uint32_t pos, int snap_idx = -1) {
        if (pos >= max_ctx) { std::fprintf(stderr, "Context overflow\n"); std::exit(1); }
        uint32_t H = cfg.hidden_size;
        vk->begin();
        vk->dispatch(vk->p_embed, PCEmbedRMSNorm{w_embed, w_embed_norm, s_x, token_id, H, cfg.embed_scale, cfg.embedding_norm_eps}, 1);
        vk->barrier();
        record_single_layers(pos);

        if (snap_idx >= 0) {
            vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferCopy sc_cp{0, 0, linear_state_bytes};
            vkCmdCopyBuffer(vk->cb, buf_state.buf, draft_snaps[snap_idx].buf, 1, &sc_cp);
        }

        vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, w_norm, s_x_norm, H, cfg.rms_norm_eps}, 1);
        vk->barrier();
        vk->dispatch(vk->p_matvec, PCMatvec{w_lm_head, s_x_norm, s_logits, cfg.vocab_size, H}, (cfg.vocab_size + 7) / 8);
        vk->barrier();
        vk->dispatch(vk->p_argmax1, PCArgmax1{s_logits, s_arg_val, s_arg_idx, cfg.vocab_size}, 128);
        vk->barrier();
        vk->dispatch(vk->p_argmax2, PCArgmax2{s_arg_val, s_arg_idx, s_arg_out, 128}, 1);
        vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferCopy cp{s_arg_out - buf_scratch.addr, 0, 4};
        vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_readback.buf, 1, &cp);
        vk->submit_and_wait();
        return *(const uint32_t*)buf_readback.mapped;
    }

    void restore_linear_snap(uint32_t snap_idx) {
        vk->begin();
        VkBufferCopy cp{0, 0, linear_state_bytes};
        vkCmdCopyBuffer(vk->cb, draft_snaps[snap_idx].buf, buf_state.buf, 1, &cp);
        vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        vk->submit_and_wait();
    }

    // Batched forward for prefill (write_state=1, save_spec=0, out_pred=nullptr)
    // or speculative verify (write_state=0, save_spec=1, out_pred!=nullptr)
    void forward_batch(const uint32_t* toks, uint32_t B, uint32_t pos, bool write_state, bool save_spec,
                       uint32_t* out_pred) {
        // Prefill splits at both mute boundaries, so every row has the same policy.
        const int32_t muted_layer = mute.layer_at(pos);
        if (B == 0 || B > MAX_BATCH || pos + B > max_ctx) {
            std::fprintf(stderr, "Bad batch B=%u pos=%u\n", B, pos);
            std::exit(1);
        }
        uint32_t H = cfg.hidden_size;
        uint32_t I = cfg.intermediate_size;
        uint32_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        uint32_t val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        uint32_t attn_q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t attn_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t gdn_tiles = (cfg.linear_value_head_dim + 31u) / 32u;
        uint32_t ws = write_state ? 1u : 0u;

        std::memcpy(buf_tok_stage.mapped, toks, B * 4ULL);
        vk->begin();
        VkBufferCopy tcp{0, s_tok_ids - buf_scratch.addr, B * 4ULL};
        vkCmdCopyBuffer(vk->cb, buf_tok_stage.buf, buf_scratch.buf, 1, &tcp);
        vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        vk->dispatch(vk->p_embed_b, PCEmbedRMSNormBatch{w_embed, w_embed_norm, s_tok_ids, s_x, H, cfg.embed_scale, cfg.embedding_norm_eps}, B);
        vk->barrier();

        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerAddrs& L = layers[i];
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.input_ln, s_x_norm, H, cfg.rms_norm_eps}, B);
            vk->barrier();

            if (L.is_linear) {
                uint64_t q_dst  = save_spec ? L.sv_q : s_q;
                uint64_t k_dst  = save_spec ? L.sv_k : s_k;
                uint64_t v_dst  = save_spec ? L.sv_v : s_v;
                uint64_t a_dst  = save_spec ? L.sv_a : s_a;
                uint64_t b_dst  = save_spec ? L.sv_b : s_b;
                uint64_t qc_dst = save_spec ? L.sv_q_conv : s_q_conv;
                uint64_t kc_dst = save_spec ? L.sv_k_conv : s_k_conv;
                uint64_t vc_dst = save_spec ? L.sv_v_conv : s_v_conv;

                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_q_proj, s_x_norm, q_dst, key_dim, H, B}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_k_proj, s_x_norm, k_dst, key_dim, H, B}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_v_proj, s_x_norm, v_dst, val_dim, H, B}, (val_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_a_proj, s_x_norm, a_dst, cfg.linear_num_value_heads, H, B}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_b_proj, s_x_norm, b_dst, cfg.linear_num_value_heads, H, B}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_g_proj, s_x_norm, s_g,   val_dim, H, B}, (val_dim + 7) / 8);
                vk->barrier();

                vk->dispatch(vk->p_sconv_b, PCShortConvBatch{q_dst, L.lin_q_conv, L.st_conv_q, qc_dst, key_dim, B, ws}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv_b, PCShortConvBatch{k_dst, L.lin_k_conv, L.st_conv_k, kc_dst, key_dim, B, ws}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv_b, PCShortConvBatch{v_dst, L.lin_v_conv, L.st_conv_v, vc_dst, val_dim, B, ws}, (val_dim + 255) / 256);
                vk->barrier();

                vk->dispatch(vk->p_gdn_b, PCGdnBatch{qc_dst, kc_dst, vc_dst, a_dst, b_dst, L.lin_A_log, L.lin_dt_bias, L.st_gdn, s_attn_out,
                                                     cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                                     cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                                     cfg.linear_allow_neg_eigval ? 1u : 0u, B, ws},
                             cfg.linear_num_value_heads * gdn_tiles);
                vk->barrier();

                vk->dispatch(vk->p_norm_gated, PCRMSNormGated{s_attn_out, s_g, L.lin_o_norm, s_attn_norm, cfg.linear_value_head_dim, 1e-5f},
                             B * cfg.linear_num_value_heads);
                vk->barrier();

                vk->dispatch(vk->p_mat_b, PCMatBatch{L.lin_o_proj, s_attn_norm, s_proj_out, H, val_dim, B}, (H + 7) / 8);
                vk->barrier();
            } else if ((int32_t)i != ablate_attn_layer) {
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.attn_q_proj, s_x_norm, s_q, attn_q_dim, H, B}, (attn_q_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.attn_k_proj, s_x_norm, s_k, attn_kv_dim, H, B}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.attn_v_proj, s_x_norm, s_v, attn_kv_dim, H, B}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_mat_b, PCMatBatch{L.attn_gate,   s_x_norm, s_g, attn_q_dim, H, B}, (attn_q_dim + 7) / 8);
                vk->barrier();

                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_q, L.attn_q_norm, s_q_conv, cfg.head_dim, cfg.rms_norm_eps}, B * cfg.num_attention_heads);
                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_k, L.attn_k_norm, s_k_conv, cfg.head_dim, cfg.rms_norm_eps}, B * cfg.num_key_value_heads);
                vk->barrier();

                vk->dispatch(vk->p_kv_store_b, PCKVStore{s_k_conv, s_v, L.st_k_cache, L.st_v_cache, pos, cfg.num_key_value_heads, cfg.head_dim},
                             cfg.num_key_value_heads, B);
                vk->barrier();

                vk->dispatch(vk->p_attn_b, PCAttnDecode{s_q_conv, L.st_k_cache, L.st_v_cache, s_g, s_attn_out, pos,
                                                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, 0u},
                             cfg.num_attention_heads, B);
                vk->barrier();

                vk->dispatch(vk->p_mat_b, PCMatBatch{L.attn_o_proj, s_attn_out, s_proj_out, H, attn_q_dim, B}, (H + 7) / 8);
                vk->barrier();
            }

            if (L.is_linear || ((int32_t)i != ablate_attn_layer && (int32_t)i != muted_layer)) {
                vk->dispatch(vk->p_post_res_b, PCPostNormResAdd{s_proj_out, L.post_attn_ln, s_x, H, cfg.rms_norm_eps}, B);
                vk->barrier();
            }

            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.ffn_ln, s_x_norm, H, cfg.rms_norm_eps}, B);
            vk->barrier();
            vk->dispatch(vk->p_mat_swiglu_b, PCMatSwigluBatch{L.gate_proj, L.up_proj, s_x_norm, s_mlp_act, I, H, B}, (I + 7) / 8);
            vk->barrier();
            vk->dispatch(vk->p_mat_b, PCMatBatch{L.down_proj, s_mlp_act, s_proj_out, H, I, B}, (H + 7) / 8);
            vk->barrier();
            vk->dispatch(vk->p_post_res_b, PCPostNormResAdd{s_proj_out, L.post_ffn_ln, s_x, H, cfg.rms_norm_eps}, B);
            vk->barrier();
        }

        if (out_pred != nullptr) {
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, w_norm, s_x_norm, H, cfg.rms_norm_eps}, B);
            vk->barrier();
            vk->dispatch(vk->p_mat_b, PCMatBatch{w_lm_head, s_x_norm, s_logits, cfg.vocab_size, H, B}, (cfg.vocab_size + 7) / 8);
            vk->barrier();
            for (uint32_t b = 0; b < B; ++b) {
                uint64_t lg_addr = s_logits + (uint64_t)b * cfg.vocab_size * 4ULL;
                uint64_t av_addr = s_arg_val + (uint64_t)b * 128ULL * 4ULL;
                uint64_t ai_addr = s_arg_idx + (uint64_t)b * 128ULL * 4ULL;
                vk->dispatch(vk->p_argmax1, PCArgmax1{lg_addr, av_addr, ai_addr, cfg.vocab_size}, 128);
            }
            vk->barrier();
            for (uint32_t b = 0; b < B; ++b) {
                uint64_t av_addr = s_arg_val + (uint64_t)b * 128ULL * 4ULL;
                uint64_t ai_addr = s_arg_idx + (uint64_t)b * 128ULL * 4ULL;
                uint64_t ao_addr = s_arg_out + (uint64_t)b * 4ULL;
                vk->dispatch(vk->p_argmax2, PCArgmax2{av_addr, ai_addr, ao_addr, 128}, 1);
            }
            vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferCopy cp{s_arg_out - buf_scratch.addr, 0, (uint64_t)B * 4ULL};
            vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_readback.buf, 1, &cp);
        }

        vk->submit_and_wait();
        if (out_pred != nullptr) {
            std::memcpy(out_pred, buf_readback.mapped, B * 4ULL);
        }
    }

    void commit_linear_states(uint32_t n_commit) {
        if (n_commit == 0) return;
        uint32_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        uint32_t val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        uint32_t gdn_tiles = (cfg.linear_value_head_dim + 31u) / 32u;

        vk->begin();
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerAddrs& L = layers[i];
            if (!L.is_linear) continue;
            vk->dispatch(vk->p_sconv_b, PCShortConvBatch{L.sv_q, L.lin_q_conv, L.st_conv_q, 0, key_dim, n_commit, 1u}, (key_dim + 255) / 256);
            vk->dispatch(vk->p_sconv_b, PCShortConvBatch{L.sv_k, L.lin_k_conv, L.st_conv_k, 0, key_dim, n_commit, 1u}, (key_dim + 255) / 256);
            vk->dispatch(vk->p_sconv_b, PCShortConvBatch{L.sv_v, L.lin_v_conv, L.st_conv_v, 0, val_dim, n_commit, 1u}, (val_dim + 255) / 256);
            vk->dispatch(vk->p_gdn_b, PCGdnBatch{L.sv_q_conv, L.sv_k_conv, L.sv_v_conv, L.sv_a, L.sv_b,
                                                 L.lin_A_log, L.lin_dt_bias, L.st_gdn, 0,
                                                 cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                                 cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                                 cfg.linear_allow_neg_eigval ? 1u : 0u, n_commit, 1u},
                         cfg.linear_num_value_heads * gdn_tiles);
        }
        vk->barrier();
        vk->submit_and_wait();
    }

    struct ProfileStats {
        double embed_us = 0, gdn_projs_us = 0, gdn_conv_us = 0, gdn_step_us = 0, gdn_norm_us = 0, gdn_o_us = 0;
        double attn_projs_us = 0, attn_qk_kv_dec_us = 0, attn_o_us = 0, peri_res_us = 0, mlp_us = 0;
        double lm_head_us = 0, readback_us = 0, total_gpu_us = 0;
    };

    uint32_t forward_token_greedy_profiled(uint32_t token_id, uint32_t pos, ProfileStats& st) {
        uint32_t H = cfg.hidden_size;
        uint32_t I = cfg.intermediate_size;
        uint32_t key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        uint32_t val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        uint32_t attn_q_dim = cfg.num_attention_heads * cfg.head_dim;
        uint32_t attn_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        uint32_t gdn_tiles = (cfg.linear_value_head_dim + 31u) / 32u;
        uint32_t lin_idx = 0;
        uint32_t q_idx = 0;
        uint32_t q_max_est = 16 + cfg.num_hidden_layers * 16;
        vk->begin();
        vk->ts_reset(q_max_est);
        uint32_t t_start = q_idx; vk->ts_mark(q_idx++);

        vk->dispatch(vk->p_embed, PCEmbedRMSNorm{w_embed, w_embed_norm, s_x, token_id, H, cfg.embed_scale, cfg.embedding_norm_eps}, 1);
        vk->barrier();
        uint32_t t_embed = q_idx; vk->ts_mark(q_idx++);

        struct LayerTS { bool is_lin; uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10; };
        std::vector<LayerTS> lts(cfg.num_hidden_layers);

        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerAddrs& L = layers[i];
            LayerTS& lt = lts[i];
            lt.is_lin = L.is_linear;
            lt.t0 = q_idx; vk->ts_mark(q_idx++);
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.input_ln, s_x_norm, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            lt.t1 = q_idx; vk->ts_mark(q_idx++);

            if (L.is_linear) {
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_q_proj, s_x_norm, s_q, key_dim, H}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_k_proj, s_x_norm, s_k, key_dim, H}, (key_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_v_proj, s_x_norm, s_v, val_dim, H}, (val_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_a_proj, s_x_norm, s_a, cfg.linear_num_value_heads, H}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_b_proj, s_x_norm, s_b, cfg.linear_num_value_heads, H}, (cfg.linear_num_value_heads + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_g_proj, s_x_norm, s_g, val_dim, H}, (val_dim + 7) / 8);
                vk->barrier();
                if (capture_gdn_a) {
                    vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    VkBufferCopy acp{s_a - buf_scratch.addr,
                                     (s_a_log_dump - buf_scratch.addr) + (uint64_t)lin_idx * cfg.linear_num_value_heads * 4ULL,
                                     (uint64_t)cfg.linear_num_value_heads * 4ULL};
                    vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_scratch.buf, 1, &acp);
                    vk->barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                }
                ++lin_idx;
                lt.t2 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_sconv, PCShortConv{s_q, L.lin_q_conv, L.st_conv_q, s_q_conv, key_dim}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv, PCShortConv{s_k, L.lin_k_conv, L.st_conv_k, s_k_conv, key_dim}, (key_dim + 255) / 256);
                vk->dispatch(vk->p_sconv, PCShortConv{s_v, L.lin_v_conv, L.st_conv_v, s_v_conv, val_dim}, (val_dim + 255) / 256);
                vk->barrier();
                lt.t3 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_gdn_b, PCGdnBatch{s_q_conv, s_k_conv, s_v_conv, s_a, s_b, L.lin_A_log, L.lin_dt_bias, L.st_gdn, s_attn_out,
                                                     cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                                     cfg.linear_key_head_dim, cfg.linear_value_head_dim,
                                                     cfg.linear_allow_neg_eigval ? 1u : 0u, 1u, 1u},
                             cfg.linear_num_value_heads * gdn_tiles);
                vk->barrier();
                lt.t4 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_norm_gated, PCRMSNormGated{s_attn_out, s_g, L.lin_o_norm, s_attn_norm, cfg.linear_value_head_dim, 1e-5f},
                             cfg.linear_num_value_heads);
                vk->barrier();
                lt.t5 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_matvec, PCMatvec{L.lin_o_proj, s_attn_norm, s_proj_out, H, val_dim}, (H + 7) / 8);
                vk->barrier();
                lt.t6 = q_idx; vk->ts_mark(q_idx++);
            } else {
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_q_proj, s_x_norm, s_q, attn_q_dim, H}, (attn_q_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_k_proj, s_x_norm, s_k, attn_kv_dim, H}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_v_proj, s_x_norm, s_v, attn_kv_dim, H}, (attn_kv_dim + 7) / 8);
                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_gate,   s_x_norm, s_g, attn_q_dim, H}, (attn_q_dim + 7) / 8);
                vk->barrier();
                lt.t2 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_q, L.attn_q_norm, s_q_conv, cfg.head_dim, cfg.rms_norm_eps}, cfg.num_attention_heads);
                vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_k, L.attn_k_norm, s_k_conv, cfg.head_dim, cfg.rms_norm_eps}, cfg.num_key_value_heads);
                vk->barrier();
                vk->dispatch(vk->p_kv_store, PCKVStore{s_k_conv, s_v, L.st_k_cache, L.st_v_cache, pos, cfg.num_key_value_heads, cfg.head_dim},
                             cfg.num_key_value_heads);
                vk->barrier();
                vk->dispatch(vk->p_attn, PCAttnDecode{s_q_conv, L.st_k_cache, L.st_v_cache, s_g, s_attn_out, pos,
                                                      cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, 0u},
                             cfg.num_attention_heads);
                vk->barrier();
                lt.t3 = q_idx; vk->ts_mark(q_idx++);

                vk->dispatch(vk->p_matvec, PCMatvec{L.attn_o_proj, s_attn_out, s_proj_out, H, attn_q_dim}, (H + 7) / 8);
                vk->barrier();
                lt.t4 = q_idx; vk->ts_mark(q_idx++);
            }

            lt.t7 = q_idx; vk->ts_mark(q_idx++);
            vk->dispatch(vk->p_post_res, PCPostNormResAdd{s_proj_out, L.post_attn_ln, s_x, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, L.ffn_ln, s_x_norm, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            lt.t8 = q_idx; vk->ts_mark(q_idx++);

            vk->dispatch(vk->p_matvec_swiglu, PCMatvecSwiglu{L.gate_proj, L.up_proj, s_x_norm, s_mlp_act, I, H}, (I + 7) / 8);
            vk->barrier();
            vk->dispatch(vk->p_matvec, PCMatvec{L.down_proj, s_mlp_act, s_proj_out, H, I}, (H + 7) / 8);
            vk->barrier();
            lt.t9 = q_idx; vk->ts_mark(q_idx++);

            vk->dispatch(vk->p_post_res, PCPostNormResAdd{s_proj_out, L.post_ffn_ln, s_x, H, cfg.rms_norm_eps}, 1);
            vk->barrier();
            lt.t10 = q_idx; vk->ts_mark(q_idx++);
        }

        uint32_t t_lm0 = q_idx; vk->ts_mark(q_idx++);
        vk->dispatch(vk->p_rmsnorm, PCRMSNorm{s_x, w_norm, s_x_norm, H, cfg.rms_norm_eps}, 1);
        vk->barrier();
        vk->dispatch(vk->p_matvec, PCMatvec{w_lm_head, s_x_norm, s_logits, cfg.vocab_size, H}, (cfg.vocab_size + 7) / 8);
        vk->barrier();
        vk->dispatch(vk->p_argmax1, PCArgmax1{s_logits, s_arg_val, s_arg_idx, cfg.vocab_size}, 128);
        vk->barrier();
        vk->dispatch(vk->p_argmax2, PCArgmax2{s_arg_val, s_arg_idx, s_arg_out, 128}, 1);
        vk->barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        uint32_t t_lm1 = q_idx; vk->ts_mark(q_idx++);
        VkBufferCopy cp{s_arg_out - buf_scratch.addr, 0, 4};
        vkCmdCopyBuffer(vk->cb, buf_scratch.buf, buf_readback.buf, 1, &cp);
        uint32_t t_end = q_idx; vk->ts_mark(q_idx++, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vk->submit_and_wait();

        std::vector<uint64_t> ts(q_idx);
        VK_CHECK(vkGetQueryPoolResults(vk->dev, vk->qp, 0, q_idx, q_idx * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        auto us = [&](uint32_t a, uint32_t b) -> double {
            return (double)(ts[b] - ts[a]) * (double)vk->ts_period_ns / 1000.0;
        };
        st.embed_us += us(t_start, t_embed);
        st.total_gpu_us += us(t_start, t_end);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const auto& lt = lts[i];
            st.peri_res_us += us(lt.t0, lt.t1) + us(lt.t7, lt.t8) + us(lt.t9, lt.t10);
            st.mlp_us      += us(lt.t8, lt.t9);
            if (lt.is_lin) {
                st.gdn_projs_us += us(lt.t1, lt.t2);
                st.gdn_conv_us  += us(lt.t2, lt.t3);
                st.gdn_step_us  += us(lt.t3, lt.t4);
                st.gdn_norm_us  += us(lt.t4, lt.t5);
                st.gdn_o_us     += us(lt.t5, lt.t6);
            } else {
                st.attn_projs_us     += us(lt.t1, lt.t2);
                st.attn_qk_kv_dec_us += us(lt.t2, lt.t3);
                st.attn_o_us         += us(lt.t3, lt.t4);
            }
        }
        st.lm_head_us += us(t_lm0, t_lm1);
        st.readback_us += us(t_lm1, t_end);
        return *(const uint32_t*)buf_readback.mapped;
    }
};

static uint32_t sample_token(const float* logits, uint32_t vocab, float temp, float top_p, std::mt19937& rng) {
    if (temp <= 0.0f) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    float max_v = *std::max_element(logits, logits + vocab);
    std::vector<std::pair<float, uint32_t>> probs(vocab);
    double sum = 0.0;
    for (uint32_t i = 0; i < vocab; ++i) {
        float p = std::exp((logits[i] - max_v) / temp);
        probs[i] = {p, i};
        sum += p;
    }
    if (top_p < 1.0f) {
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            cum += probs[keep].first / sum;
            if (cum >= top_p) { ++keep; break; }
        }
        probs.resize(std::max<size_t>(1, keep));
        sum = 0.0;
        for (const auto& kv : probs) sum += kv.first;
    }
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& kv : probs) {
        acc += kv.first;
        if (acc >= r) return kv.second;
    }
    return probs.back().second;
}

static std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::stoul(tok));
    }
    return out;
}

struct GenStats {
    double prefill_ms = 0.0, decode_ms = 0.0;
    double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
    uint32_t rounds = 0, total_accepted = 0, total_drafted = 0;
};

static void prefill_prompt(OlmicroEngine& eng, const std::vector<uint32_t>& prompt, size_t count, int32_t wipe_gdn_at = -1) {
    size_t i = 0;
    while (i < count) {
        if (wipe_gdn_at >= 0 && (int32_t)i == wipe_gdn_at) {
            eng.wipe_linear_state();
        }
        size_t limit = eng.mute.prefill_limit(i, count);
        if (wipe_gdn_at > (int32_t)i) limit = std::min<size_t>(limit, (size_t)wipe_gdn_at);
        uint32_t chunk = (uint32_t)std::min<size_t>(MAX_BATCH, limit - i);
        bool crosses_window = (eng.attn_window > 0 && i + chunk > eng.attn_window_from);
        if (chunk == 1 || crosses_window) {
            eng.forward_token(prompt[i], (uint32_t)i, false);
            i += 1;
        } else {
            eng.forward_batch(&prompt[i], chunk, (uint32_t)i, true, false, nullptr);
            i += chunk;
        }
    }
}

static std::vector<uint32_t> generate_tokens(OlmicroEngine& eng, OlmicroEngine* draft, uint32_t spec_k,
                                             const std::vector<uint32_t>& prompt, uint32_t max_new, float temp,
                                             float top_p, uint32_t seed, uint32_t eos, GenStats& gs, int32_t wipe_gdn_at = -1) {
    eng.reset_state();
    if (draft) draft->reset_state();
    gs = {};
    std::vector<uint32_t> gen;
    if (max_new == 0) return gen;

    auto t0 = std::chrono::steady_clock::now();
    uint32_t pos = 0;
    prefill_prompt(eng, prompt, prompt.size() - 1, wipe_gdn_at);
    if (wipe_gdn_at >= 0 && (int32_t)(prompt.size() - 1) == wipe_gdn_at) eng.wipe_linear_state();
    pos = (uint32_t)(prompt.size() - 1);

    if (!draft || temp > 0.0f || spec_k == 0) {
        std::mt19937 rng(seed);
        uint32_t nxt = 0;
        const float* logits = nullptr;
        if (temp <= 0.0f) nxt = eng.forward_token_greedy(prompt.back(), pos++);
        else logits = eng.forward_token(prompt.back(), pos++, true);
        auto t1 = std::chrono::steady_clock::now();

        for (uint32_t step = 0; step < max_new; ++step) {
            if (temp > 0.0f) nxt = sample_token(logits, eng.cfg.vocab_size, temp, top_p, rng);
            gen.push_back(nxt);
            if (nxt == eos || step + 1 >= max_new) break;
            if (temp <= 0.0f) nxt = eng.forward_token_greedy(nxt, pos++);
            else logits = eng.forward_token(nxt, pos++, true);
        }
        auto t2 = std::chrono::steady_clock::now();
        gs.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        gs.decode_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return gen;
    }

    // Speculative prefill: target processes prompt[0..L-1] producing cur_tok, draft processes prompt[0..L-1]
    uint32_t cur_tok = eng.forward_token_greedy(prompt.back(), pos++);
    prefill_prompt(*draft, prompt, prompt.size());
    auto t1 = std::chrono::steady_clock::now();

    gen.push_back(cur_tok);
    uint32_t k_cap = std::min<uint32_t>(spec_k, MAX_BATCH - 1);
    std::vector<uint32_t> d_tok(k_cap);
    std::vector<uint32_t> v_tok(k_cap + 1);
    std::vector<uint32_t> p_tok(k_cap + 1);

    while (gen.size() < max_new && cur_tok != eos) {
        uint32_t k_cur = std::min<uint32_t>(k_cap, max_new - (uint32_t)gen.size());
        if (k_cur == 0) break;

        auto td0 = std::chrono::steady_clock::now();
        uint32_t d_in = cur_tok;
        for (uint32_t s = 0; s < k_cur; ++s) {
            d_tok[s] = draft->forward_token_greedy(d_in, pos + s, (int)s);
            d_in = d_tok[s];
        }
        auto td1 = std::chrono::steady_clock::now();

        v_tok[0] = cur_tok;
        for (uint32_t s = 0; s < k_cur; ++s) v_tok[s + 1] = d_tok[s];
        uint32_t B = k_cur + 1;
        eng.forward_batch(v_tok.data(), B, pos, false, true, p_tok.data());
        auto tv1 = std::chrono::steady_clock::now();

        uint32_t a = 0;
        while (a < k_cur && p_tok[a] == d_tok[a]) ++a;

        bool hit_eos = false;
        uint32_t n_commit = a + 1;
        for (uint32_t s = 0; s < a && gen.size() < max_new; ++s) {
            gen.push_back(d_tok[s]);
            if (d_tok[s] == eos) {
                hit_eos = true;
                n_commit = s + 1;
                break;
            }
        }
        if (!hit_eos && gen.size() < max_new) {
            gen.push_back(p_tok[a]);
            if (p_tok[a] == eos) hit_eos = true;
        }

        auto tc0 = std::chrono::steady_clock::now();
        if (!hit_eos && gen.size() < max_new) {
            eng.commit_linear_states(n_commit);
            if (a < k_cur) {
                draft->restore_linear_snap(a);
            } else {
                draft->forward_token(d_tok[k_cur - 1], pos + k_cur, false);
            }
        }
        auto tc1 = std::chrono::steady_clock::now();

        gs.draft_ms  += std::chrono::duration<double, std::milli>(td1 - td0).count();
        gs.verify_ms += std::chrono::duration<double, std::milli>(tv1 - td1).count();
        gs.commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        gs.rounds++;
        gs.total_accepted += a;
        gs.total_drafted  += k_cur;

        pos += n_commit;
        cur_tok = p_tok[a];
    }

    auto t2 = std::chrono::steady_clock::now();
    gs.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    gs.decode_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return gen;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/olmicro-275m-base";
    std::string draft_dir;
    std::string shader_dir = "shaders";
    std::string tokens_csv;
    std::string tokens_file;
    std::string out_bin;
    bool dump_logits = false;
    bool serve_stdio = false;
    bool profile = false;
    bool dump_gdn_decay = false;
    bool eval_ppl = false;
    int32_t wipe_gdn_at = -1;
    int32_t ablate_attn_layer = -1;
    uint32_t attn_window = 0;
    uint32_t attn_window_from = 0;
    uint32_t max_ctx = 4096;
    uint32_t max_new = 64;
    uint32_t spec_k = 5;
    float temp = 0.0f;
    float top_p = 1.0f;
    uint32_t seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--draft-dir" && i + 1 < argc) draft_dir = argv[++i];
        else if (a == "--spec-k" && i + 1 < argc) spec_k = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--shader-dir" && i + 1 < argc) shader_dir = argv[++i];
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--tokens-file" && i + 1 < argc) tokens_file = argv[++i];
        else if (a == "--dump-logits") dump_logits = true;
        else if (a == "--out-bin" && i + 1 < argc) out_bin = argv[++i];
        else if (a == "--max-new" && i + 1 < argc) max_new = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--serve-stdio") serve_stdio = true;
        else if (a == "--profile") profile = true;
        else if (a == "--dump-gdn-decay") dump_gdn_decay = true;
        else if (a == "--eval-ppl") eval_ppl = true;
        else if (a == "--wipe-gdn-at" && i + 1 < argc) wipe_gdn_at = std::stoi(argv[++i]);
        else if (a == "--ablate-attn-layer" && i + 1 < argc) ablate_attn_layer = std::stoi(argv[++i]);
        else if (a == "--attn-window" && i + 1 < argc) attn_window = (uint32_t)std::stoul(argv[++i]);
        else if (a == "--attn-window-from" && i + 1 < argc) attn_window_from = (uint32_t)std::stoul(argv[++i]);
    }

    VkCtx vk;
    vk.init(shader_dir);

    OlmicroEngine eng;
    eng.init(vk, model_dir, max_ctx, 0);
    eng.ablate_attn_layer = ablate_attn_layer;
    eng.attn_window = attn_window;
    eng.attn_window_from = attn_window_from;

    OlmicroEngine draft_eng;
    OlmicroEngine* draft_ptr = nullptr;
    if (!draft_dir.empty()) {
        draft_eng.init(vk, draft_dir, max_ctx, MAX_BATCH);
        draft_ptr = &draft_eng;
    }

    if (serve_stdio) {
        std::cout << "READY\n" << std::flush;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            JsonVal req = parse_json_str(line);
            std::vector<uint32_t> prompt;
            if (auto* t = req.get("tokens")) {
                for (const auto& x : t->arr) prompt.push_back((uint32_t)x.as_int());
            }
            if (prompt.empty()) {
                std::cout << "{\"error\":\"empty tokens\"}\n" << std::flush;
                continue;
            }
            uint32_t req_max = req.get("max_new_tokens") ? (uint32_t)req.get("max_new_tokens")->as_int(64) : 64;
            float req_temp = req.get("temperature") ? (float)req.get("temperature")->as_double(0.0) : 0.0f;
            float req_top_p = req.get("top_p") ? (float)req.get("top_p")->as_double(1.0) : 1.0f;
            uint32_t req_seed = req.get("seed") ? (uint32_t)req.get("seed")->as_int(0) : 0;
            uint32_t eos = req.get("eos_token_id") ? (uint32_t)req.get("eos_token_id")->as_int(eng.cfg.eos_token_id)
                                                   : eng.cfg.eos_token_id;
            eng.ablate_attn_layer = req.get("ablate_attn_layer") ? (int32_t)req.get("ablate_attn_layer")->as_int(-1) : ablate_attn_layer;
            if (const char* err = eng.configure_attention_mute(req, draft_ptr && spec_k > 0 && req_temp <= 0.0f)) {
                std::cout << "{\"error\":\"" << err << "\"}\n" << std::flush;
                continue;
            }
            eng.attn_window = req.get("attn_window") ? (uint32_t)req.get("attn_window")->as_int(0) : attn_window;
            eng.attn_window_from = req.get("attn_window_from") ? (uint32_t)req.get("attn_window_from")->as_int(0) : attn_window_from;
            int32_t req_wipe = req.get("wipe_gdn_at") ? (int32_t)req.get("wipe_gdn_at")->as_int(-1) : wipe_gdn_at;
            GenStats gs{};
            auto gen = generate_tokens(eng, draft_ptr, spec_k, prompt, req_max, req_temp, req_top_p, req_seed, eos, gs, req_wipe);
            double tok_s = gs.decode_ms > 0.0 ? (double)gen.size() * 1000.0 / gs.decode_ms : 0.0;

            std::cout << "{\"generated\":[";
            for (size_t i = 0; i < gen.size(); ++i) {
                if (i) std::cout << ",";
                std::cout << gen[i];
            }
            std::cout << "],\"prefill_ms\":" << gs.prefill_ms << ",\"decode_ms\":" << gs.decode_ms
                      << ",\"tok_s\":" << tok_s << ",\"rounds\":" << gs.rounds
                      << ",\"accepted\":" << gs.total_accepted << ",\"drafted\":" << gs.total_drafted
                      << ",\"draft_ms\":" << gs.draft_ms << ",\"verify_ms\":" << gs.verify_ms
                      << ",\"commit_ms\":" << gs.commit_ms << "}\n" << std::flush;
        }
        return 0;
    }

    if (!tokens_file.empty()) tokens_csv = read_file_str(tokens_file);
    auto prompt = parse_csv_u32(tokens_csv);
    if (profile) {
        std::vector<uint32_t> wp = {791, 6864, 315, 9822, 374};
        if (!prompt.empty()) wp = prompt;
        uint32_t pos = 0;
        for (size_t i = 0; i + 1 < wp.size(); ++i) eng.forward_token(wp[i], pos++, false);
        uint32_t tok = eng.forward_token_greedy(wp.back(), pos++);
        for (int w = 0; w < 8; ++w) tok = eng.forward_token_greedy(tok, pos++);

        OlmicroEngine::ProfileStats st{};
        int N = 32;
        auto w0 = std::chrono::steady_clock::now();
        for (int s = 0; s < N; ++s) {
            tok = eng.forward_token_greedy_profiled(tok, pos++, st);
        }
        auto w1 = std::chrono::steady_clock::now();
        double wall_us = std::chrono::duration<double, std::micro>(w1 - w0).count() / N;
        double gpu_us = st.total_gpu_us / N;
        double active_bytes = (double)eng.total_weight_bytes -
                              (double)eng.cfg.vocab_size * eng.cfg.hidden_size * 2.0;
        auto p = [&](const char* name, double v) {
            double avg = v / N;
            std::printf("  %-18s %8.1f us  (%5.1f%%)\n", name, avg, 100.0 * avg / gpu_us);
        };
        std::printf("Profile (%d decode steps, ts_period=%.2f ns):\n", N, vk.ts_period_ns);
        p("embed", st.embed_us);
        p("gdn_projs", st.gdn_projs_us);
        p("gdn_conv", st.gdn_conv_us);
        p("gdn_step", st.gdn_step_us);
        p("gdn_norm_gated", st.gdn_norm_us);
        p("gdn_o_proj", st.gdn_o_us);
        p("attn_projs", st.attn_projs_us);
        p("attn_qk_kv_dec", st.attn_qk_kv_dec_us);
        p("attn_o_proj", st.attn_o_us);
        p("peri_norms_res", st.peri_res_us);
        p("mlp", st.mlp_us);
        p("lm_head+argmax", st.lm_head_us);
        p("readback(4B)", st.readback_us);
        std::printf("  GPU total:         %8.1f us (%.1f tok/s, %.1f GB/s eff)\n",
                    gpu_us, 1e6 / gpu_us, active_bytes / (gpu_us * 1e3));
        std::printf("  CPU wall total:    %8.1f us (%.1f tok/s, overhead=%.1f us, %.1f GB/s eff)\n",
                    wall_us, 1e6 / wall_us, wall_us - gpu_us, active_bytes / (wall_us * 1e3));
        return 0;
    }

    if (prompt.empty()) {
        std::fprintf(stderr, "Provide --tokens id1,id2,...\n");
        return 1;
    }


    if (dump_gdn_decay) {
        eng.reset_state();
        eng.capture_gdn_a = true;
        size_t n_lin = eng.linear_layer_indices.size();
        size_t n_heads = eng.cfg.linear_num_value_heads;
        std::vector<double> decay_sum(n_lin * n_heads, 0.0);
        std::vector<float> a_vals;
        for (size_t t = 0; t < prompt.size(); ++t) {
            eng.forward_token(prompt[t], (uint32_t)t, false);
            eng.read_last_a(a_vals);
            for (size_t li = 0; li < n_lin; ++li) {
                for (size_t h = 0; h < n_heads; ++h) {
                    double a_log = (double)eng.host_A_log[li][h];
                    double dt_bias = (double)eng.host_dt_bias[li][h];
                    double a_in = (double)a_vals[li * n_heads + h] + dt_bias;
                    double sp = (a_in > 20.0) ? a_in : std::log(1.0 + std::exp(a_in));
                    double dec = std::exp(-std::exp(a_log) * sp);
                    decay_sum[li * n_heads + h] += dec;
                }
            }
        }
        std::cout << "{\"n_tokens\":" << prompt.size() << ",\"layers\":[";
        for (size_t li = 0; li < n_lin; ++li) {
            if (li) std::cout << ",";
            std::cout << "{\"layer\":" << eng.linear_layer_indices[li] << ",\"mean_decay\":[";
            for (size_t h = 0; h < n_heads; ++h) {
                if (h) std::cout << ",";
                std::cout << (decay_sum[li * n_heads + h] / (double)prompt.size());
            }
            std::cout << "],\"halflife_tokens\":[";
            for (size_t h = 0; h < n_heads; ++h) {
                if (h) std::cout << ",";
                double d = std::min(0.9999999, std::max(1e-9, decay_sum[li * n_heads + h] / (double)prompt.size()));
                double hl = std::log(0.5) / std::log(d);
                std::cout << hl;
            }
            std::cout << "]}";
        }
        std::cout << "]}\n";
        return 0;
    }

    if (eval_ppl) {
        eng.reset_state();
        double nll = 0.0;
        size_t cnt = 0;
        for (size_t t = 0; t + 1 < prompt.size(); ++t) {
            const float* lg = eng.forward_token(prompt[t], (uint32_t)t, true);
            uint32_t target = prompt[t + 1];
            float mx = *std::max_element(lg, lg + eng.cfg.vocab_size);
            double sum_exp = 0.0;
            for (uint32_t v = 0; v < eng.cfg.vocab_size; ++v) sum_exp += std::exp((double)lg[v] - (double)mx);
            double log_p = ((double)lg[target] - (double)mx) - std::log(sum_exp);
            nll -= log_p;
            ++cnt;
        }
        double mean_loss = cnt ? nll / (double)cnt : 0.0;
        std::cout << "{\"n_tokens\":" << cnt << ",\"loss\":" << mean_loss << ",\"ppl\":" << std::exp(mean_loss) << "}\n";
        return 0;
    }

    if (dump_logits) {
        const float* logits = nullptr;
        uint32_t pos = 0;
        for (size_t i = 0; i < prompt.size(); ++i) {
            logits = eng.forward_token(prompt[i], pos++, i + 1 == prompt.size());
        }
        if (!out_bin.empty()) {
            std::ofstream f(out_bin, std::ios::binary);
            f.write((const char*)logits, (std::streamsize)eng.cfg.vocab_size * 4);
        }
        std::vector<uint32_t> idx(eng.cfg.vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        std::cout << "top10:";
        for (int i = 0; i < 10; ++i) std::cout << " " << idx[i] << ":" << logits[idx[i]];
        std::cout << "\n";
        return 0;
    }

    GenStats gs{};
    auto gen = generate_tokens(eng, draft_ptr, spec_k, prompt, max_new, temp, top_p, seed, eng.cfg.eos_token_id, gs, wipe_gdn_at);
    double tok_s = gs.decode_ms > 0.0 ? (double)gen.size() * 1000.0 / gs.decode_ms : 0.0;

    std::cout << "{\"prompt_len\":" << prompt.size() << ",\"generated\":[";
    for (size_t i = 0; i < gen.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << gen[i];
    }
    std::cout << "],\"prefill_ms\":" << gs.prefill_ms << ",\"decode_ms\":" << gs.decode_ms
              << ",\"tok_s\":" << tok_s << ",\"rounds\":" << gs.rounds
              << ",\"accepted\":" << gs.total_accepted << ",\"drafted\":" << gs.total_drafted
              << ",\"draft_ms\":" << gs.draft_ms << ",\"verify_ms\":" << gs.verify_ms
              << ",\"commit_ms\":" << gs.commit_ms << "}\n";
    return 0;
}
