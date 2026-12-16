#pragma once

#include <gguf.h>
#include <ggml-backend.h>
#include <llama-ext.h>
#include <llama-model.h>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>

namespace concord {
using json = nlohmann::json;
constexpr int blocks = 24, width = 896, vocab = 151936, window = 2048;
constexpr size_t MiB = 1024 * 1024;
inline void check(bool ok, const std::string &reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

struct Range {
    int first, end;
    bool input() const { return first == 0; }
    bool head() const { return end == blocks; }
    bool owns(int i) const { return first <= i && i < end; }
    void validate() const { check(first >= 0 && first < end && end <= blocks, "invalid interval"); }
};

struct Weight {
    int64_t x, y;
    ggml_type type;
    size_t bytes;
};
using Manifest = std::map<std::string, Weight>;

// Validate the entire supported schema before the patched loader can relax its count check.
// A head-only owner of tied weights still loads the input matrix, under its original name.
inline Manifest inspect(const std::string &path, Range r) {
    r.validate();
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    auto *f = file.get();
    check(f != nullptr, "invalid GGUF directory");
    auto arch = gguf_find_key(f, "general.architecture");
    check(arch >= 0 && gguf_get_kv_type(f, arch) == GGUF_TYPE_STRING &&
              std::string(gguf_get_val_str(f, arch)) == "qwen2",
          "unsupported architecture");
    for (const auto &[key, value] :
         std::map<std::string, uint32_t>{{"block_count", blocks},
                                         {"embedding_length", width},
                                         {"feed_forward_length", 4864},
                                         {"attention.head_count", 14},
                                         {"attention.head_count_kv", 2}}) {
        auto id = gguf_find_key(f, ("qwen2." + key).c_str());
        check(id >= 0 && gguf_get_kv_type(f, id) == GGUF_TYPE_UINT32 &&
                  gguf_get_val_u32(f, id) == value,
              "unsupported geometry: " + key);
    }
    auto size = std::filesystem::file_size(path);
    const auto start = gguf_get_data_offset(f);
    check(start <= size, "truncated GGUF metadata");
    Manifest wanted;
    int64_t seen = 0;
    auto tensor = [&](bool own, const std::string &name, int64_t x, int64_t y = 1) {
        auto id = gguf_find_tensor(f, name.c_str());
        check(id >= 0, "missing tensor: " + name);
        auto ne = gguf_get_tensor_ne(f, id);
        const auto type = gguf_get_tensor_type(f, id);
        const auto offset = gguf_get_tensor_offset(f, id), bytes = gguf_get_tensor_size(f, id);
        check(ne[0] == x && ne[1] == y && ne[2] == 1 && ne[3] == 1, "bad tensor shape: " + name);
        check(offset <= size - start && bytes <= size - start - offset,
              "truncated tensor: " + name);
        if (own)
            wanted.emplace(name, Weight{x, y, type, bytes});
        ++seen;
    };
    bool tied = gguf_find_tensor(f, "output.weight") < 0;
    tensor(r.input() || (r.head() && tied), "token_embd.weight", width, vocab);
    tensor(r.head(), "output_norm.weight", width);
    if (!tied)
        tensor(r.head(), "output.weight", width, vocab);
    for (int i = 0; i < blocks; i++) {
        std::string p = "blk." + std::to_string(i) + ".";
        bool own = r.owns(i);
        tensor(own, p + "attn_norm.weight", width);
        for (auto k : {"q", "k", "v"}) {
            int dim = *k == 'q' ? width : 128;
            tensor(own, p + "attn_" + k + ".weight", width, dim);
            tensor(own, p + "attn_" + k + ".bias", dim);
        }
        tensor(own, p + "attn_output.weight", width, width);
        tensor(own, p + "ffn_norm.weight", width);
        tensor(own, p + "ffn_gate.weight", width, 4864);
        tensor(own, p + "ffn_up.weight", width, 4864);
        tensor(own, p + "ffn_down.weight", 4864, width);
    }
    check(gguf_get_n_tensors(f) == seen, "unexpected tensor in GGUF");
    return wanted;
}

inline size_t bytes_of(const Manifest &m) {
    size_t bytes = 0;
    for (auto &entry : m)
        bytes += entry.second.bytes;
    return bytes;
}

inline json audit_weights(llama_model *model, const Manifest &m) {
    json loaded = json::object();
    for (const auto &[name, t] : llama_internal_get_tensor_map(model)) {
        check(m.count(name) && t && t->data, "unexpected or unallocated tensor: " + name);
        const auto &w = m.at(name);
        check(t->ne[0] == w.x && t->ne[1] == w.y && t->ne[2] == 1 && t->ne[3] == 1 &&
                  t->type == w.type && ggml_nbytes(t) == w.bytes,
              "tensor mismatch: " + name);
        loaded[name] = w.bytes;
    }
    check(loaded.size() == m.size(), "missing owned tensor");
    return loaded;
}

inline json audit_kv(llama_context *ctx, Range r) {
    json names = json::object();
    for (auto *t : llama_memory_get_tensors(llama_get_memory(ctx))) {
        check(t->data != nullptr, "unallocated KV tensor");
        auto *base = t->view_src ? t->view_src : t;
        names[base->name] = ggml_nbytes(base);
    }
    for (int i = r.first; i < r.end; ++i) {
        for (auto prefix : {"cache_k_l", "cache_v_l"}) {
            auto key = prefix + std::to_string(i);
            check(names.contains(key) && names.at(key) == window * 128 * 2,
                  "missing KV tensor " + key + " (" + std::to_string(names.size()) + " tensors)");
        }
    }
    check(names.size() == size_t(2 * (r.end - r.first)), "unowned KV tensors");
    return names;
}
} // namespace concord
