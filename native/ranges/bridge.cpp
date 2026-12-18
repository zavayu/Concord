#include "bridge.hpp"
#include "stage.hpp"
#include "transfer.hpp"
using namespace concord;

namespace {
struct Session {
    explicit Session(const char *path) : root(path) {}
    std::string root;
    std::string local_artifact;
    uint64_t generation = 0, sequence = 0, request = 0;
    std::unique_ptr<Stage> stage;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> vocabulary{nullptr, llama_model_free};
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler{nullptr,
                                                                          llama_sampler_free};
    Range span{};
    size_t budget = 1024 * MiB;
    TransferDevice gpu;
    void run(Frame &f, void *data) {
        check(f.magic == version && f.generation && f.request && f.sequence == sequence + 1 &&
                  f.bytes <= capacity,
              "bad frame");
        if (!generation) {
            check(f.op == Hello && f.sequence == 1 && f.request == 1, "expected hello");
            generation = f.generation;
            request = 1;
        } else {
            check(f.op != Hello && f.generation == generation, "generation");
            if (f.op == Reset)
                ++request;
            check(f.request == request, "request");
        }
        ++sequence;
        auto shape = [&](uint64_t type, uint64_t rows, uint64_t cols) {
            check(f.type == type && f.rows == rows && f.cols == cols &&
                      f.bytes == rows * cols * (type == 3 ? 1 : 4),
                  "shape");
        };
        auto output = [&](uint64_t type, uint64_t rows, uint64_t cols, const void *src) {
            f.type = type;
            f.rows = rows;
            f.cols = cols;
            f.bytes = rows * cols * (type == 4 ? 8 : 4);
            check(f.bytes <= capacity, "output");
            std::memcpy(data, src, f.bytes);
        };
        if (f.op != Tokenize && f.op != Chat && f.op != Piece && f.op != Forward &&
            f.op != Transfer && f.op != Scores && f.op != LocalArtifact && f.op != CountChat)
            shape(0, 0, 0);
        if (f.op != Load && f.op != LoadVulkan && f.op != LoadCuda && f.op != Inspect &&
            f.op != Budget && f.op != DeviceMemory && f.op != ConfigureSampler)
            check(!f.first && !f.end && !f.aux, "reserved");
        switch (f.op) {
        case ConfigureSampler: {
            check(stage && span.head() && f.first <= UINT32_MAX && f.end <= UINT32_MAX &&
                      f.aux < UINT32_MAX,
                  "sampler");
            auto decode = [](uint32_t bits) {
                float value;
                std::memcpy(&value, &bits, sizeof(value));
                return value;
            };
            const auto temperature = decode(uint32_t(f.first));
            const auto top_p = decode(uint32_t(f.end));
            check(temperature >= 0.0001f && temperature <= 2 && top_p > 0 && top_p <= 1,
                  "sampling range");
            sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
            check(bool(sampler), "sampler allocation");
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
            if (top_p < 1)
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(uint32_t(f.aux)));
            break;
        }
        case CountChat: {
            check((stage || !local_artifact.empty()) && f.bytes && f.bytes <= 65536,
                  "tokenizer input");
            shape(3, 1, f.bytes);
            if (!stage && !vocabulary) {
                auto mp = llama_model_default_params();
                mp.vocab_only = true;
                mp.n_gpu_layers = 0;
                vocabulary.reset(llama_model_load_from_file(local_artifact.c_str(), mp));
                check(bool(vocabulary), "tokenizer load");
            }
            const int n = llama_tokenize(
                stage ? stage->input_vocab() : llama_model_get_vocab(vocabulary.get()),
                static_cast<char *>(data), int(f.bytes), nullptr, 0, false, true);
            std::memset(data, 0, f.bytes);
            check(n < 0 && n >= -65536, "token count");
            f.aux = uint64_t(-n);
            f.type = f.rows = f.cols = f.bytes = 0;
            break;
        }
        case DeviceMemory: {
            check(!f.first && !f.end && (f.aux == 1 || f.aux == 2), "device query");
            auto device = discrete_accelerator(f.aux == 1 ? "Vulkan" : "CUDA");
            size_t avail = 0, total = 0;
            ggml_backend_dev_memory(device, &avail, &total);
            uint64_t values[] = {avail, total};
            output(4, 1, 2, values);
            f.aux = 0;
            break;
        }
        case LocalArtifact:
            check(!stage && f.bytes && f.bytes <= 32768 && !std::memchr(data, 0, f.bytes),
                  "local artifact");
            shape(3, 1, f.bytes);
            vocabulary.reset();
            local_artifact.assign(static_cast<char *>(data), f.bytes);
            f.type = f.rows = f.cols = f.bytes = 0;
            break;
        case Hello:
            f.aux = capacity;
            break;
        case Usage: {
            check(bool(stage), "unloaded");
            auto &report = stage->telemetry;
            const auto &actual =
                report.at(report.contains("allocated_total") ? "allocated_total" : "allocated_cpu");
            uint64_t values[] = {actual.at("weights").get<uint64_t>(),
                                 actual.at("kv").get<uint64_t>(),
                                 actual.at("compute").get<uint64_t>()};
            output(4, 1, 3, values);
            break;
        }
        case Budget:
            check(!stage && !f.first && !f.end && f.aux && f.aux <= 32ull * 1024 * MiB, "budget");
            budget = size_t(f.aux);
            break;
        case Inspect:
        case LoadVulkan:
        case LoadCuda:
        case Load: {
            check(!stage && f.first < f.end && f.end <= capacity_geometry.layers && f.aux >= 1 &&
                      f.aux <= 3,
                  "plan");
            span = {int(f.first), int(f.end), f.aux == 3 ? capacity_geometry : fixture_geometry};
            const std::string path = !local_artifact.empty()
                                         ? local_artifact
                                         : root + (f.aux == 3   ? "/models/qwen32.gguf"
                                                   : f.aux == 1 ? "/models/qwen.gguf"
                                                                : "/models/tied.gguf");
            if (f.op == Inspect)
                f.aux = bytes_of(inspect(path, span));
            else {
                auto dev = f.op == LoadVulkan ? discrete_vulkan()
                           : f.op == LoadCuda ? discrete_accelerator("CUDA")
                                              : nullptr;
                stage = std::make_unique<Stage>(path, span, budget, nullptr, llama_init_from_model,
                                                dev);
                f.aux =
                    stage->telemetry.at(dev ? "estimated_device" : "estimated_cpu").get<size_t>();
            }
            break;
        }
        case Piece: {
            check(bool(stage), "unloaded");
            shape(1, 1, 1);
            int id;
            std::memcpy(&id, data, 4);
            auto [text, eos] = stage->piece(id);
            f.type = 3;
            f.bytes = f.cols = text.size();
            f.aux = eos;
            std::memcpy(data, text.data(), text.size());
            break;
        }
        case Chat:
        case Tokenize: {
            check(stage && f.bytes && f.bytes <= 65536, "text");
            shape(3, 1, f.bytes);
            auto ids =
                stage->tokenize(std::string(static_cast<char *>(data), f.bytes), f.op == Chat);
            output(1, ids.size(), 1, ids.data());
            break;
        }
        case Scores:
        case Forward: {
            check(stage && f.rows && f.rows <= 512, "batch");
            const int width = span.geometry.hidden, vocab = span.geometry.tokens;
            check(f.op != Scores || span.head(), "scores require projection");
            shape(span.input() ? 1 : 2, f.rows, span.input() ? 1 : width);
            Tokens ids;
            Floats input;
            if (span.input()) {
                ids.resize(f.rows);
                std::memcpy(ids.data(), data, f.bytes);
            } else {
                input.resize(f.rows * width);
                std::memcpy(input.data(), data, f.bytes);
            }
            auto values = stage->forward(ids, input);
            f.aux = stage->telemetry.at("positions").get<size_t>();
            if (f.op == Scores)
                output(2, 1, vocab, values.data());
            else if (span.head()) {
                auto id = greedy(values, vocab);
                if (sampler) {
                    std::vector<llama_token_data> tokens;
                    tokens.reserve(vocab);
                    for (int i = 0; i < vocab; ++i)
                        tokens.push_back({i, values[i], 0});
                    llama_token_data_array candidates{tokens.data(), tokens.size(), -1, false};
                    llama_sampler_apply(sampler.get(), &candidates);
                    check(candidates.selected >= 0 && size_t(candidates.selected) < candidates.size,
                          "sampling failed");
                    id = candidates.data[candidates.selected].id;
                }
                output(1, 1, 1, &id);
            } else
                output(2, f.rows, width, values.data());
            break;
        }
        case Transfer:
            check(f.rows && f.rows <= 512, "batch");
            shape(2, f.rows, width);
            gpu.roundtrip(data, f.bytes);
            break;
        case Reset:
            check(bool(stage), "unloaded");
            sampler.reset();
            stage->reset_sequence();
            break;
        case Unload:
            local_artifact.clear();
            budget = 1024 * MiB;
            ++request;
            [[fallthrough]];
        case Shutdown:
            sampler.reset();
            stage.reset();
            break;
        default:
            throw std::runtime_error("operation");
        }
        f.op |= 0x100;
    }
};
} // namespace
API void *cc_create(const char *root) noexcept {
    try {
        static const bool init = [] {
            llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
            llama_backend_init();
            return true;
        }();
        (void)init;
        return new Session(root);
    } catch (...) {
        return nullptr;
    }
}
API int cc_call(void *state, Frame *frame, void *data) noexcept {
    try {
        static_cast<Session *>(state)->run(*frame, data);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Concord bridge: %s\n", e.what());
        return 1;
    } catch (...) {
        return 1;
    }
}
API void cc_destroy(void *state) noexcept { delete static_cast<Session *>(state); }
