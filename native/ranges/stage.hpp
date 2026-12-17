#pragma once
#include "ownership.hpp"
#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

namespace concord {
using Floats = std::vector<float>;
using Tokens = std::vector<llama_token>;
using Rows = std::map<int, Floats>;

inline llama_token greedy(const Floats &scores) {
    check(scores.size() == vocab, "expected projected logits");
    return int(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

// Callback for a monolithic reference. Save all positions at the requested cuts.
struct Trace {
    std::set<int> cuts;
    Rows rows;
    bool failed = false;
    static bool observe(ggml_tensor *t, bool ask, void *opaque) noexcept {
        auto &trace = *static_cast<Trace *>(opaque);
        if (std::strncmp(t->name, "l_out-", 6) != 0)
            return false;
        int cut = std::atoi(t->name + 6) + 1;
        if (ask)
            return trace.cuts.count(cut) != 0;
        try {
            check(t->type == GGML_TYPE_F32 && t->ne[0] == width && t->ne[1] > 0 &&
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
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr,
                                                                            llama_batch_ext_free};
    int position = 0;
    const size_t cap;
    void account() {
        size_t weights = 0, kv = 0, compute = 0;
        for (auto &[buft, m] : llama_get_memory_breakdown(ctx.get())) {
            weights += m.model;
            kv += m.context;
            compute += m.compute;
        }
        telemetry["allocated_cpu"] = {{"weights", weights}, {"kv", kv}, {"compute", compute}};
        check(weights >= telemetry.at("estimated_weights").get<size_t>() &&
                  weights <= telemetry.at("estimated_weights").get<size_t>() + MiB,
              "unexpected weight allocation");
        check(kv == size_t(r.end - r.first) * MiB,
              "unexpected KV allocation: " + std::to_string(kv));
        check(weights + kv + compute <= cap, "backend allocations exceed cap");
    }

  public:
    json telemetry;
    Stage(const std::string &path, Range span, size_t budget, Trace *trace = nullptr,
          decltype(&llama_init_from_model) allocate = llama_init_from_model)
        : r(span), cap(budget) {
        const auto expected = inspect(path, r);
        const size_t weights = bytes_of(expected), kv = (r.end - r.first) * MiB;
        // CPU admission allowance for context, vocab, buffers and runtime metadata.
        const size_t estimate = weights + kv + 96 * MiB;
        check(estimate <= cap, "estimated CPU bytes exceed cap");
        telemetry = {{"begin", r.first},
                     {"end", r.end},
                     {"input", r.input()},
                     {"head", r.head()},
                     {"mapped_model_bytes", 0},
                     {"estimated_weights", weights},
                     {"estimated_kv", kv},
                     {"estimated_cpu", estimate},
                     {"budget", cap}};
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.check_tensors = true;
        if (!trace) {
            mp.concord_begin = r.first;
            mp.concord_end = r.end;
        } else
            check(r.input() && r.head(), "oracle must cover all layers");
        model.reset(llama_model_load_from_file(path.c_str(), mp));
        check(bool(model), "weight allocation or load failed");
        telemetry["weights"] = audit_weights(model.get(), expected);
        auto cp = llama_context_default_params();
        cp.n_ctx = window;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_outputs_max = r.head() ? 1 : 512;
        cp.n_threads = cp.n_threads_batch = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.embeddings = !r.head();
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        if (trace) {
            cp.cb_eval = Trace::observe;
            cp.cb_eval_user_data = trace;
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
            const int idx = r.input() ? llama_batch_ext_add_token(batch.get(), 0, ids[i])
                                      : llama_batch_ext_add_embd(
                                            batch.get(), 0, {input.data() + i * width, 1, width});
            check(
                idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                    llama_batch_ext_set_output_logits(batch.get(), idx, !r.head() || i + 1 == rows),
                "batch rejected");
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
              "forward pass failed");
        const float *p =
            r.head() ? llama_get_logits_ith(ctx.get(), -1) : llama_get_embeddings(ctx.get());
        check(p != nullptr, "missing output");
        Floats result(p, p + (r.head() ? vocab : rows * width));
        if (!position) {
            telemetry["kv"] = audit_kv(ctx.get(), r);
            account();
        }
        position += int(rows);
        telemetry["positions"] = position;
        return result;
    }
};
} // namespace concord
