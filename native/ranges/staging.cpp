#include "stage.hpp"
#include <ggml-alloc.h>
#include <chrono>
#include <iostream>
using namespace concord;
using Clock = std::chrono::steady_clock;

static json measure(ggml_backend_dev_t dev, int rows) {
    auto type = ggml_backend_dev_buffer_type(dev);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead() * 2, nullptr, true}), ggml_free);
    check(bool(ctx), "context");
    auto *t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), type), ggml_backend_buffer_free);
    check(buffer && storage(t) == type && !ggml_backend_buft_is_host(type), "placement");
    Floats input(rows * width), output(input.size());
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(i % 127) / 127;
    json timings = json::array();
    for (int i = 0; i < 110; i++) {
        input[i] = float(i + 1);
        auto t0 = Clock::now();
        ggml_backend_tensor_set(t, input.data(), 0, ggml_nbytes(t));
        auto t1 = Clock::now();
        ggml_backend_tensor_get(t, output.data(), 0, ggml_nbytes(t));
        auto t2 = Clock::now();
        check(input == output, "transfer mismatch");
        if (i >= 10)
            timings.push_back(
                {std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
                 std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count()});
    }
    return timings;
}
int main(int argc, char **argv) {
    try {
        llama_backend_init();
        check(argc == 1 || (argc == 2 && std::string(argv[1]) == "cuda"),
              "usage: concord-staging [cuda]");
        auto device = argc == 2 ? discrete_accelerator("CUDA") : discrete_vulkan();
        json out;
        for (int n : {1, 39, 512})
            out[std::to_string(n)] = measure(device, n);
        llama_backend_free();
        std::cout << out.dump() << "\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
