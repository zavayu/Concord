// Single-process CPU oracle. Only consume verified, trusted fixtures.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ggml-backend.h>
#include <gguf.h>
#include <iostream>
#include <llama.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using json = nlohmann::json;

static void require(bool condition, const char *why) {
    if (!condition)
        throw std::runtime_error(why);
}

static uint64_t peak_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS stats{};
    require(GetProcessMemoryInfo(GetCurrentProcess(), &stats, sizeof(stats)),
            "working set unavailable");
    return stats.PeakWorkingSetSize;
#else
    rusage stats{};
    require(getrusage(RUSAGE_SELF, &stats) == 0, "RSS unavailable");
    return uint64_t(stats.ru_maxrss) * 1024;
#endif
}

// Capture the final position of the last microbatch at three real block boundaries.
struct Trace {
    json rows = json::object();
    bool failed = false;
};

static bool observe(ggml_tensor *t, bool ask, void *opaque) noexcept {
    auto &trace = *static_cast<Trace *>(opaque);
    if (ask) {
        return !strcmp(t->name, "l_out-0") || !strcmp(t->name, "l_out-11") ||
               !strcmp(t->name, "l_out-23");
    }
    try {
        require(t->type == GGML_TYPE_F32 && t->ne[0] == 896 && t->ne[1] > 0 && t->ne[2] == 1 &&
                    t->ne[3] == 1 && t->nb[0] == sizeof(float),
                "unexpected layer shape");
        float row[896];
        ggml_backend_tensor_get(t, row, (t->ne[1] - 1) * t->nb[1], sizeof(row));
        double sum = 0, squares = 0;
        for (double x : row) {
            require(std::isfinite(x), "nonfinite hidden state");
            sum += x;
            squares += x * x;
        }
        trace.rows[t->name] = {{"mean", sum / 896}, {"rms", std::sqrt(squares / 896)}};
        return true;
    } catch (...) {
        trace.failed = true;
        return false;
    }
}

static json run(const char *path, int steps, const std::string &prompt,
                const std::vector<llama_token> &forced) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    require(file && gguf_find_tensor(file.get(), "token_embd.weight") >= 0, "invalid GGUF");
    const bool tied = gguf_find_tensor(file.get(), "output.weight") < 0;
    file.reset();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    require(model && llama_model_n_layer(model.get()) == 24 &&
                llama_model_n_embd(model.get()) == 896,
            "expected Qwen2.5 0.5B");
    const auto *vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);

    // Fixed ChatML rendering, shared across both quantizations.
    const std::string text = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are "
                             "a helpful assistant.<|im_end|>\n"
                             "<|im_start|>user\n" +
                             prompt + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<llama_token> tokens(2048);
    int n = llama_tokenize(vocab, text.data(), int(text.size()), tokens.data(), int(tokens.size()),
                           false, true);
    require(n > 0 && n + steps <= 2048, "prompt and output exceed context");
    tokens.resize(n);

    Trace trace;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = observe;
    cp.cb_eval_user_data = &trace;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    require(bool(ctx), "context creation failed");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(bool(batch), "batch creation failed");
    llama_pos pos = 0;
    auto decode = [&](const llama_token *p, int count) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i, ++pos) {
            int idx = llama_batch_ext_add_token(batch.get(), 0, p[i]);
            require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                        llama_batch_ext_set_output_logits(batch.get(), idx, i + 1 == count),
                    "invalid batch");
        }
        trace.rows = json::object();
        require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                "decode failed");
        require(!trace.failed && trace.rows.size() == 3, "missing layer observations");
    };
    for (int i = 0; i < n; i += 512)
        decode(tokens.data() + i, std::min(512, n - i));

    json samples = json::array();
    json chosen_logits = json::array();
    std::vector<llama_token> generated;
    std::string output;
    for (int i = 0; i < steps; ++i) {
        const float *logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits && n_vocab >= 5, "missing logits");
        int best = 0;
        for (int j = 0; j < n_vocab; ++j) {
            require(std::isfinite(logits[j]), "nonfinite logits");
            if (logits[j] > logits[best])
                best = j;
        }
        const llama_token next = forced.empty() ? best : forced.at(i);
        require(next >= 0 && next < n_vocab, "invalid teacher token");
        chosen_logits.push_back(logits[next]);
        const bool eos = llama_vocab_is_eog(vocab, next);
        if (i == 0 || i == 1 || i == steps - 1 || eos) {
            std::vector<int> ids(n_vocab);
            for (int j = 0; j < n_vocab; ++j)
                ids[j] = j;
            std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int b) {
                return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
            });
            json top = json::array();
            for (int j = 0; j < 5; ++j)
                top.push_back({{"id", ids[j]}, {"logit", logits[ids[j]]}});
            samples.push_back({{"step", i}, {"hidden", trace.rows}, {"top", top}});
        }
        generated.push_back(next);
        if (eos)
            break;
        char piece[512];
        int len = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        require(len >= 0, "oversize token");
        output.append(piece, len);
        if (i + 1 < steps)
            decode(&next, 1);
    }
    return {{"tied", tied},
            {"chosen_logits", chosen_logits},
            {"model_bytes", llama_model_size(model.get())},
            {"peak_rss_bytes", peak_bytes()},
            {"prompt_ids", tokens},
            {"generated_ids", generated},
            {"output", output},
            {"samples", samples}};
}

int main(int argc, char **argv) {
    try {
        require(argc == 3 || (argc == 4 && !strcmp(argv[3], "--force")),
                "usage: concord-reference MODEL STEPS [--force] < prompt");
        const int steps = std::stoi(argv[2]);
        std::string prompt;
        require(steps > 0 && steps <= 2048 && std::getline(std::cin, prompt) &&
                    prompt.size() <= 65536,
                "invalid fixture");
        std::vector<llama_token> forced;
        if (argc == 4) {
            std::string line;
            std::getline(std::cin, line);
            forced = json::parse(line).get<std::vector<llama_token>>();
            require(int(forced.size()) == steps, "wrong teacher sequence length");
        }
        llama_backend_init();
        const auto result = run(argv[1], steps, prompt, forced);
        llama_backend_free();
        std::cout << result.dump() << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "reference: " << e.what() << '\n';
        return 1;
    }
}
