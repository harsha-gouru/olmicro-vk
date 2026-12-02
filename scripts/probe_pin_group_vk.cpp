// Independent held-out KV group repeat, using the primary probe's snapshot and layout.
#define OLMICRO_PIN_GROUP_PROBE
#include "probe_pin_cache.cpp"

namespace {
struct GroupSwap {
    const char* name;
    uint32_t mask;
    bool keys;
};

void restore_groups(OlmicroEngine& eng, const GpuBuf& snapshot, const GroupSwap& op,
                    uint32_t a, uint32_t b) {
    const auto& layer = eng.layers.at(19);
    VkDeviceSize group_bytes = VkDeviceSize(eng.cfg.head_dim) * sizeof(float);
    VkDeviceSize stride = group_bytes * eng.cfg.num_key_value_heads;
    std::vector<VkBufferCopy> edits;
    auto add_exchange = [&](uint64_t base) {
        uint64_t ax = slot_offset(eng, base, a, stride), bx = slot_offset(eng, base, b, stride);
        for (uint32_t g = 0; g < eng.cfg.num_key_value_heads; ++g) {
            if ((op.mask & (1u << g)) == 0) continue;
            uint64_t x = ax + g * group_bytes, y = bx + g * group_bytes;
            edits.push_back({x, y, group_bytes});
            edits.push_back({y, x, group_bytes});
        }
    };
    if (op.mask) add_exchange(layer.st_v_cache);
    if (op.keys) add_exchange(layer.st_k_cache);

    VkCtx& vk = *eng.vk;
    vk.begin();
    transfer_barrier(vk);
    VkBufferCopy whole{0, 0, eng.buf_state.size};
    vkCmdCopyBuffer(vk.cb, snapshot.buf, eng.buf_state.buf, 1, &whole);
    if (!edits.empty()) {
        vk.barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBuffer(vk.cb, snapshot.buf, eng.buf_state.buf, uint32_t(edits.size()), edits.data());
    }
    vk.barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    vk.submit_and_wait();
}

std::string group_probe(OlmicroEngine& eng, const GpuBuf& snapshot, const JsonVal& req) {
    const auto* tokens = req.get("tokens");
    const uint32_t vocab = eng.cfg.vocab_size;
    if (!tokens || tokens->type != JsonVal::ARR || tokens->arr.size() < 4 || tokens->arr.size() > eng.max_ctx)
        throw std::runtime_error("invalid prompt length");
    std::vector<uint32_t> ids;
    for (const auto& v : tokens->arr) ids.push_back(checked_uint(&v, vocab - 1));
    uint32_t pos = uint32_t(ids.size() - 1);
    uint32_t a = checked_uint(req.get("target_suffix_position"), pos - 1);
    uint32_t b = checked_uint(req.get("decoy_suffix_position"), pos - 1);
    uint32_t target = checked_uint(req.get("target_suffix_id"), vocab - 1);
    uint32_t foil = checked_uint(req.get("decoy_suffix_id"), vocab - 1);
    if (!a || !b || a == b || target == foil || ids[a] != target || ids[b] != foil ||
        ids[a-1] != ids.back() || ids[b-1] != ids.back())
        throw std::runtime_error("source positions or shared prefix mismatch");
    uint32_t selected = 1u << checked_uint(req.get("selected_group"), 7);
    const GroupSwap ops[] = {{"baseline", 0, false}, {"swap_all", 255, false},
                             {"selected_only", selected, false}, {"except_selected", 255u ^ selected, false},
                             {"selected_keys_and_values", selected, true}};
    eng.reset_state();
    prefill_prompt(eng, ids, pos);
    save_prefill(eng, snapshot);
    std::ostringstream out;
    out << std::setprecision(12) << "{\"results\":[";
    for (const auto& op : ops) {
        restore_groups(eng, snapshot, op, a, b);
        const float* logits = eng.forward_token(ids.back(), pos, true);
        if (!std::all_of(logits, logits+vocab, [](float x) {return std::isfinite(x);}))
            throw std::runtime_error("nonfinite logits");
        uint32_t top = uint32_t(std::max_element(logits, logits+vocab) - logits);
        if (&op != ops) out << ',';
        out << "{\"condition\":\"" << op.name << "\",\"group_mask\":" << op.mask
            << ",\"swap_keys\":" << (op.keys ? "true" : "false") << ",\"first_token_id\":" << top
            << ",\"top_logit\":" << logits[top] << ",\"target_logit\":" << logits[target]
            << ",\"foil_logit\":" << logits[foil] << '}';
    }
    out << "]}";
    return out.str();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: probe_pin_group_vk MODEL_DIR SHADER_DIR MAX_CTX\n";
        return 2;
    }
    VkCtx vk;
    vk.init(argv[2]);
    OlmicroEngine eng;
    eng.init(vk, argv[1], uint32_t(std::stoul(argv[3])));
    if (eng.cfg.num_key_value_heads != 8 || eng.cfg.num_attention_heads != 16 ||
        eng.layers.size() <= 19 || eng.layers[19].is_linear)
        throw std::runtime_error("expected eight KV groups at attention layer 19");
    GpuBuf snapshot = vk.alloc(eng.buf_state.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::cout << "READY\n" << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            std::cout << group_probe(eng, snapshot, parse_json_str(line)) << '\n' << std::flush;
        } catch (const std::exception& e) {
            std::cerr << e.what() << '\n';
            std::cout << "{\"error\":\"invalid group repeat or output; see stderr\"}\n" << std::flush;
        }
    }
    vk.free_buf(snapshot);
}
