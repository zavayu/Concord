#pragma once
#include "ownership.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <functional>

namespace concord {
using Floats = std::vector<float>;
using Tokens = std::vector<llama_token>;
using Rows = std::map<int, Floats>;

inline ggml_backend_dev_t discrete_accelerator(const std::string &backend) {
    check(backend == "Vulkan" || backend == "CUDA", "unsupported accelerator backend");
    check(backend != "Vulkan" || (!std::getenv("GGML_VK_ALLOW_SYSMEM_FALLBACK") &&
                                  !std::getenv("GGML_VK_PREFER_HOST_MEMORY")),
          "host memory override forbidden for forced Vulkan");
    check(backend != "CUDA" || !std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY"),
          "unified memory forbidden for forced CUDA");
    ggml_backend_dev_t selected = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        auto reg = ggml_backend_dev_backend_reg(dev);
        if (backend != ggml_backend_reg_name(reg) ||
            ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU)
            continue;
        check(!selected, "ambiguous discrete " + backend + " devices");
        selected = dev;
    }
    check(selected, "no discrete " + backend + " device");
    return selected;
}

inline ggml_backend_dev_t discrete_vulkan() { return discrete_accelerator("Vulkan"); }

inline ggml_backend_buffer_type_t storage(const ggml_tensor *t) {
    while (t->view_src)
        t = t->view_src;
    check(t->buffer != nullptr, "missing buffer");
    return ggml_backend_buffer_get_type(t->buffer);
}

inline llama_token greedy(const Floats &scores, size_t expected = vocab) {
    check(scores.size() == expected, "expected projected logits");
    return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

// Callback for a monolithic reference. Save all positions at the requested cuts.
struct Trace {
    int hidden = width;
    ggml_backend_buffer_type_t required = nullptr;
    std::map<std::string, size_t> operations;
    std::string misplaced;
    std::set<int> cuts;
    Rows rows;
    bool failed = false;
    bool record_devices = false;
    std::function<bool(ggml_tensor *, bool)> probe;
    static bool observe(ggml_tensor *t, bool ask, void *opaque) noexcept {
        auto &trace = *static_cast<Trace *>(opaque);
        if (ask && (trace.required || trace.record_devices) && t->op != GGML_OP_NONE &&
            t->op != GGML_OP_VIEW && t->op != GGML_OP_TRANSPOSE && t->op != GGML_OP_RESHAPE &&
            t->op != GGML_OP_PERMUTE) {
            try {
                auto type = storage(t);
                const auto key =
                    std::string(ggml_backend_buft_name(type)) + "/" + ggml_op_name(t->op);
                ++trace.operations[key];
                if (trace.required && type != trace.required && trace.misplaced.empty())
                    trace.misplaced = key + "/" + t->name;
            } catch (...) {
                trace.failed = true;
            }
        }
        if (trace.probe) {
            try {
                return trace.probe(t, ask);
            } catch (...) {
                trace.failed = true;
                return false;
            }
        }
        if (std::strncmp(t->name, "l_out-", 6) != 0)
            return false;
        int cut = std::atoi(t->name + 6) + 1;
        if (ask) {
            if (trace.record_devices && trace.cuts.count(cut)) {
                try {
                    ++trace.operations[std::string(ggml_backend_buft_name(storage(t))) + "/" +
                                       t->name];
                } catch (...) {
                    trace.failed = true;
                }
            }
            return trace.cuts.count(cut) != 0;
        }
        try {
            check(t->type == GGML_TYPE_F32 && t->ne[0] == trace.hidden && t->ne[1] > 0 &&
                      ggml_is_contiguous(t),
                  "bad trace tensor");
            auto &v = trace.rows[cut];
            v.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            return true;
        } catch (...) {
            trace.failed = true;
            return false;
        }
    }
};

class Stage {
    const Range r;
    const int width = r.geometry.hidden, vocab = r.geometry.tokens;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr,
                                                                            llama_batch_ext_free};
    int position = 0;
    const size_t cap;
    ggml_backend_dev_t devices[2] = {};
    llama_model_tensor_buft_override overrides[2] = {};
    Trace audit;
    Trace *observer = nullptr;
    void account() {
        size_t weights = 0, kv = 0, compute = 0;
        for (auto &[buft, m] : llama_get_memory_breakdown(ctx.get())) {
            if (devices[0] && observer->required) {
                telemetry["pools"][ggml_backend_buft_name(buft)] = {
                    {"weights", m.model}, {"kv", m.context}, {"compute", m.compute}};
                check((!m.model && !m.context) || buft == observer->required,
                      "off-device model or KV");
            }
            weights += m.model;
            kv += m.context;
            compute += m.compute;
        }
        telemetry[devices[0] ? "allocated_total" : "allocated_cpu"] = {
            {"weights", weights}, {"kv", kv}, {"compute", compute}};
        check(weights >= telemetry.at("estimated_weights").get<size_t>() &&
                  weights <= telemetry.at("estimated_weights").get<size_t>() + MiB,
              "unexpected weight allocation");
        check(kv == size_t(r.end - r.first) * r.geometry.kv_bytes(),
              "unexpected KV allocation: " + std::to_string(kv));
        check(weights + kv + compute <= cap, "backend allocations exceed cap");
    }

  public:
    json telemetry;
    Stage(const std::string &path, Range span, size_t budget, Trace *trace = nullptr,
          decltype(&llama_init_from_model) allocate = llama_init_from_model,
          ggml_backend_dev_t device = nullptr, int reference_layers = 0, bool offload_ops = true)
        : r(span), cap(budget) {
        const auto expected = inspect(path, r);
        if (trace)
            trace->hidden = width;
        const size_t weights = bytes_of(expected), kv = (r.end - r.first) * r.geometry.kv_bytes();
        // CPU admission allowance for context, vocab, buffers and runtime metadata.
        const size_t estimate = weights + kv + (width == fixture_geometry.hidden ? 96 : 512) * MiB;
        check(estimate <= cap,
              device ? "estimated device bytes exceed cap" : "estimated CPU bytes exceed cap");
        telemetry = {{"begin", r.first},
                     {"end", r.end},
                     {"input", r.input()},
                     {"head", r.head()},
                     {"mapped_model_bytes", 0},
                     {"estimated_weights", weights},
                     {"estimated_kv", kv},
                     {device ? "estimated_device" : "estimated_cpu", estimate},
                     {"budget", cap}};
        auto mp = llama_model_default_params();
        devices[0] = device;
        mp.devices = devices;
        // Match the standard (non-repacked) CPU weights in a Vulkan host-buffer reference.
        if (!device && !reference_layers && width == capacity_geometry.hidden)
            mp.use_extra_bufts = false;
        mp.n_gpu_layers = 0;
        if (reference_layers) {
            observer = trace;
            // A complete graph with llama.cpp's own CPU/Vulkan offload is the capacity oracle.
            check(!device && trace && r.input() && r.head() && reference_layers > 0 &&
                      reference_layers < r.geometry.layers,
                  "invalid mixed reference");
            devices[0] = discrete_vulkan();
            mp.n_gpu_layers = reference_layers + 1; // Projection counts as a separate layer.
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.main_gpu = 0;
        } else if (device) {
            observer = trace ? trace : &audit;
            observer->required = ggml_backend_dev_buffer_type(device);
            mp.n_gpu_layers = r.geometry.layers + 1;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.main_gpu = 0;
            overrides[0] = {"^token_embd[.]weight$", observer->required};
            mp.tensor_buft_overrides = overrides;
            telemetry["device"] = ggml_backend_dev_description(device);
            telemetry["backend"] = ggml_backend_dev_name(device);
        }
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.check_tensors = true;
        if (!trace || trace->probe) {
            mp.concord_begin = r.first;
            mp.concord_end = r.end;
        } else
            check(r.input() && r.head(), "oracle must cover all layers");
        model.reset(llama_model_load_from_file(path.c_str(), mp));
        check(bool(model), "weight allocation or load failed");
        telemetry["weights"] = audit_weights(model.get(), expected);
        if (reference_layers) {
            auto gpu = ggml_backend_dev_buffer_type(devices[0]);
            for (auto &[name, t] : llama_internal_get_tensor_map(model.get())) {
                bool on_gpu = name == "output.weight" || name == "output_norm.weight" ||
                              (name.rfind("blk.", 0) == 0 &&
                               std::stoi(name.substr(4)) >= r.geometry.layers - reference_layers);
                check(on_gpu ? storage(t) == gpu : ggml_backend_buft_is_host(storage(t)),
                      "unexpected reference placement: " + name);
            }
        }
        if (device)
            for (auto &[name, t] : llama_internal_get_tensor_map(model.get()))
                check(storage(t) == observer->required, "off-device weight: " + name);
        auto cp = llama_context_default_params();
        if (reference_layers)
            cp.op_offload = offload_ops;
        cp.n_ctx = window;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_outputs_max = r.head() ? 1 : 512;
        cp.n_threads = cp.n_threads_batch = 1;
        // Opt-in local capacity benchmark only. Keep the oracle and small fixtures fixed.
        if (!device && !reference_layers && width == capacity_geometry.hidden) {
            if (const char *threads = std::getenv("CONCORD_CAPACITY_CPU_THREADS")) {
                check(threads[0] >= '1' && threads[0] <= '8' && !threads[1],
                      "capacity CPU threads must be 1 through 8");
                cp.n_threads = cp.n_threads_batch = threads[0] - '0';
            }
        }
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.embeddings = !r.head();
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        if (!device)
            observer = trace;
        if (observer) {
            cp.cb_eval = Trace::observe;
            cp.cb_eval_user_data = observer;
        }
        ctx.reset(allocate(model.get(), cp));
        check(bool(ctx), "context allocation failed");
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch allocation failed");
        account();
    }
    void reset_sequence() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        position = 0;
        telemetry["positions"] = 0;
    }
    std::pair<std::string, bool> piece(int id) const {
        check(r.head() && id >= 0 && id < vocab, "invalid piece");
        auto v = llama_model_get_vocab(model.get());
        if (llama_vocab_is_eog(v, id))
            return {"", true};
        char buf[512];
        int n = llama_token_to_piece(v, id, buf, sizeof(buf), 0, false);
        check(n >= 0, "oversized piece");
        return {std::string(buf, n), false};
    }
    const llama_vocab *input_vocab() const {
        check(r.input(), "missing embeddings");
        return llama_model_get_vocab(model.get());
    }
    Tokens tokenize(const std::string &text, bool special = false) const {
        check(r.input() && text.size() <= 65536, "invalid tokenizer input");
        Tokens ids(window);
        auto n = llama_tokenize(llama_model_get_vocab(model.get()), text.data(), int(text.size()),
                                ids.data(), window, false, special);
        check(n > 0, "tokenization failed");
        ids.resize(n);
        return ids;
    }
    // Token and embedding batches use the same global sequence positions.
    // The first span performs embedding lookup, the last applies norm + projection.
    Floats forward(const Tokens &ids, const Floats &input = {}) {
        check((r.input() && input.empty()) ||
                  (!r.input() && ids.empty() && input.size() % width == 0),
              "wrong stage input");
        const auto rows = r.input() ? ids.size() : input.size() / width;
        check(rows && rows <= 512 && position + rows <= window,
              "invalid batch or exhausted context");
        for (int id : ids)
            check(id >= 0 && id < vocab, "invalid token ID");
        for (float x : input)
            check(std::isfinite(x), "nonfinite activation");
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < rows; i++) {
            const llama_pos pos = position + int(i);
            const int idx =
                r.input() ? llama_batch_ext_add_token(batch.get(), 0, ids[i])
                          : llama_batch_ext_add_embd(batch.get(), 0,
                                                     {input.data() + i * width, 1, size_t(width)});
            check(
                idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                    llama_batch_ext_set_output_logits(batch.get(), idx, !r.head() || i + 1 == rows),
                "batch rejected");
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
              "forward pass failed");
        if (devices[0] && observer->required) {
            check(!observer->failed && !observer->operations.empty(),
                  "missing accelerator operation audit");
            check(observer->misplaced.empty(), "unexpected fallback: " + observer->misplaced);
            telemetry["operations"] = observer->operations;
        }
        const float *p =
            r.head() ? llama_get_logits_ith(ctx.get(), -1) : llama_get_embeddings(ctx.get());
        check(p != nullptr, "missing output");
        Floats result(p, p + (r.head() ? vocab : rows * width));
        if (!position) {
            telemetry["kv"] = audit_kv(ctx.get(), r);
            if (devices[0] && observer->required)
                for (auto *t : llama_memory_get_tensors(llama_get_memory(ctx.get())))
                    check(storage(t) == observer->required, "off-device KV");
            account();
        }
        position += int(rows);
        telemetry["positions"] = position;
        return result;
    }
};
} // namespace concord
