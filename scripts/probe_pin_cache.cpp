// Standalone cache intervention probe; use the engine's normal prefill and decode.
#define main olmicro_original_main
#include "../src/olmicro_vk.cpp"
#undef main

#include <iomanip>
#include <stdexcept>

namespace {
struct Swap {
    const char* name;
    uint32_t layer;
    bool keys, values, prefix;
    bool mute_output = false;
};
constexpr Swap conditions[] = {
    {"baseline", 19, false, false, false},
    {"L19_suffix_keys", 19, true, false, false},
    {"L19_suffix_values", 19, false, true, false},
    {"L19_suffix_both", 19, true, true, false},
    {"L19_prefix_values", 19, false, true, true},
    {"L14_suffix_values", 14, false, true, false},
    {"L24_suffix_values", 24, false, true, false},
    {"L19_mute_output", 19, false, false, false, true},
    {"L14_mute_output", 14, false, false, false, true},
    {"L24_mute_output", 24, false, false, false, true},
};

uint32_t checked_uint(const JsonVal* v, uint32_t maximum) {
    if (!v || v->type != JsonVal::NUM || !(v->num >= 0 && v->num <= maximum) ||
        std::floor(v->num) != v->num) throw std::runtime_error("invalid integer");
    return static_cast<uint32_t>(v->num);
}

// kv_store{,_batch}.comp store float32 [position][kv_head][head_dimension].
uint64_t slot_offset(const OlmicroEngine& eng, uint64_t base, uint32_t pos, uint64_t stride) {
    if (pos >= eng.max_ctx || base < eng.buf_state.addr || (base & 3) || !stride || (stride & 3))
        throw std::runtime_error("invalid cache address, stride or position");
    uint64_t offset = base - eng.buf_state.addr;
    if ((offset & 3) || offset > eng.buf_state.size ||
        eng.max_ctx > (eng.buf_state.size - offset) / stride)
        throw std::runtime_error("cache does not fit in the state buffer");
    return offset + pos * stride;
}

void transfer_barrier(VkCtx& vk) {
    vk.barrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
}

void save_prefill(OlmicroEngine& eng, const GpuBuf& snapshot) {
    VkCtx& vk = *eng.vk;
    vk.begin();
    transfer_barrier(vk);
    VkBufferCopy all{0, 0, eng.buf_state.size};
    vkCmdCopyBuffer(vk.cb, eng.buf_state.buf, snapshot.buf, 1, &all);
    vk.barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vk.submit_and_wait();
}

void restore_and_swap(OlmicroEngine& eng, const GpuBuf& snapshot, const Swap& op,
                      uint32_t target_position, uint32_t decoy_position) {
    const auto& layer = eng.layers.at(op.layer);
    if (layer.is_linear) throw std::runtime_error("requested intervention layer lacks a KV cache");
    uint64_t stride = uint64_t(eng.cfg.num_key_value_heads) * eng.cfg.head_dim * sizeof(float);
    uint32_t a = target_position - uint32_t(op.prefix);
    uint32_t b = decoy_position - uint32_t(op.prefix);
    // Copy both directions from the pristine, separate allocation. Neither write
    // changes the source for the other direction.
    std::vector<VkBufferCopy> edits;
    auto exchange = [&](uint64_t base) {
        uint64_t x = slot_offset(eng, base, a, stride), y = slot_offset(eng, base, b, stride);
        edits.push_back({x, y, stride});
        edits.push_back({y, x, stride});
    };
    if (op.keys) exchange(layer.st_k_cache);
    if (op.values) exchange(layer.st_v_cache);

    VkCtx& vk = *eng.vk;
    vk.begin();
    transfer_barrier(vk);
    VkBufferCopy all{0, 0, eng.buf_state.size};
    vkCmdCopyBuffer(vk.cb, snapshot.buf, eng.buf_state.buf, 1, &all);
    if (!edits.empty()) {
        vk.barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBuffer(vk.cb, snapshot.buf, eng.buf_state.buf, (uint32_t)edits.size(), edits.data());
    }
    vk.barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vk.submit_and_wait();
}

std::string probe(OlmicroEngine& eng, const GpuBuf& snapshot, const JsonVal& req) {
    const JsonVal* tokens = req.get("tokens");
    if (!tokens || tokens->type != JsonVal::ARR || tokens->arr.size() < 4 || tokens->arr.size() > eng.max_ctx)
        throw std::runtime_error("invalid prompt length");
    uint32_t vocab = eng.cfg.vocab_size;
    std::vector<uint32_t> ids;
    for (const auto& t : tokens->arr) ids.push_back(checked_uint(&t, vocab - 1));
    uint32_t pos = uint32_t(ids.size() - 1);
    uint32_t a = checked_uint(req.get("target_suffix_position"), pos - 1);
    uint32_t b = checked_uint(req.get("decoy_suffix_position"), pos - 1);
    uint32_t target = checked_uint(req.get("target_suffix_id"), vocab - 1);
    uint32_t decoy = checked_uint(req.get("decoy_suffix_id"), vocab - 1);
    uint32_t period = checked_uint(req.get("period_id"), vocab - 1);
    if (!a || !b || a == b || target == decoy || ids[a] != target || ids[b] != decoy ||
        ids[a-1] != ids.back() || ids[b-1] != ids.back())
        throw std::runtime_error("cache positions do not locate both suffixes and their shared prefix");

    eng.mute = {};
    eng.reset_state();
    prefill_prompt(eng, ids, pos);
    save_prefill(eng, snapshot);
    uint32_t gpu_baseline = eng.forward_token_greedy(ids.back(), pos);
    std::vector<float> intact, logits(vocab);
    std::ostringstream out;
    out << std::setprecision(12) << "{\"gpu_baseline_id\":" << gpu_baseline << ",\"results\":[";
    for (const auto& op : conditions) {
        restore_and_swap(eng, snapshot, op, a, b);
        eng.mute = op.mute_output ? AttentionMute{(int32_t)op.layer, pos, pos + 1} : AttentionMute{};
        const float* mapped = eng.forward_token(ids.back(), pos, true);
        std::memcpy(logits.data(), mapped, vocab * sizeof(float));
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite logits");
        if (intact.empty()) intact = logits;
        else out << ',';
        uint32_t top = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        double sum = 0.0, max_delta = 0.0;
        for (uint32_t j = 0; j < vocab; ++j) {
            sum += std::exp(double(logits[j]) - logits[top]);
            max_delta = std::max(max_delta, std::abs(double(logits[j]) - intact[j]));
        }
        double logz = double(logits[top]) + std::log(sum);
        out << "{\"condition\":\"" << op.name << "\",\"max_abs_logit_delta\":" << max_delta;
        auto token_stat = [&](const char* name, uint32_t id) {
            auto rank = 1 + std::count_if(logits.begin(), logits.end(), [&](float x) { return x > logits[id]; });
            out << ",\"" << name << "\":{\"id\":" << id << ",\"logit\":" << logits[id]
                << ",\"rank\":" << rank << ",\"logprob\":" << double(logits[id]) - logz << '}';
        };
        token_stat("top", top);
        token_stat("target", target);
        token_stat("decoy", decoy);
        token_stat("period", period);
        out << '}';
    }
    out << "]}";
    return out.str();
}
} // namespace

#ifndef OLMICRO_PIN_GROUP_PROBE
int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: probe_pin_cache MODEL_DIR SHADER_DIR MAX_CTX\n";
        return 2;
    }
    VkCtx vk;
    vk.init(argv[2]);
    OlmicroEngine eng;
    eng.init(vk, argv[1], (uint32_t)std::stoul(argv[3]));
    GpuBuf snapshot = vk.alloc(eng.buf_state.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << probe(eng, snapshot, parse_json_str(line)) << '\n' << std::flush;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            std::cout << "{\"error\":\"invalid probe request or output; see stderr\"}\n" << std::flush;
        }
    }
    vk.free_buf(snapshot);
    return 0;
}
#endif
