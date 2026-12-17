#include <ggml-alloc.h>
#include <ggml-cpu.h>

// Replay a single projection at the original batch size and with just the
// selected token. Both devices receive identical GGUF bytes and FP32 inputs.
static json replay(const std::string &path, ggml_backend_dev_t device, const std::string &weight,
                   const Floats &input, const Floats &alt, int rows, size_t channel,
                   size_t row_index = 1) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    check(bool(file), "weight directory");
    auto *f = file.get();
    auto id = gguf_find_tensor(f, weight.c_str());
    check(id >= 0, "weight missing");
    auto shape = gguf_get_tensor_ne(f, id);
    const int n = int(shape[0]), m = int(shape[1]);
    auto type = gguf_get_tensor_type(f, id);
    check(rows >= 2 && row_index < size_t(rows) && input.size() == alt.size() &&
              input.size() == size_t(n) * rows && channel < size_t(m),
          "projection shape");
    std::vector<uint8_t> bytes(gguf_get_tensor_size(f, id));
    std::ifstream stream(path, std::ios::binary);
    stream.seekg(gguf_get_data_offset(f) + gguf_get_tensor_offset(f, id));
    stream.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
    check(bool(stream) && bytes.size() == ggml_row_size(type, n) * m, "weight bytes");
    auto run = [&](ggml_backend_dev_t dev, const Floats &x, bool single, bool precise = false) {
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
            ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
        check(bool(backend), "kernel backend");
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true}),
            ggml_free);
        check(bool(ctx), "replay context");
        auto *w = ggml_new_tensor_2d(ctx.get(), type, n, m);
        auto *v = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, single ? 1 : rows);
        auto *out = ggml_mul_mat(ctx.get(), w, v);
        if (precise)
            check(ggml_prec_set_acc(out, GGML_PREC_F32), "FP32 accumulation unavailable");
        check(ggml_backend_dev_supports_op(dev, out), "unsupported replay");
        auto *graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, out);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()), ggml_backend_buffer_free);
        check(bool(buffer) && storage(out) == ggml_backend_dev_buffer_type(dev),
              "kernel placement");
        ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
        ggml_backend_tensor_set(v, x.data() + (single ? row_index * n : 0), 0, ggml_nbytes(v));
        check(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS,
              "kernel compute");
        Floats y(m);
        ggml_backend_tensor_get(out, y.data(), single ? 0 : row_index * m * sizeof(float),
                                m * sizeof(float));
        return y;
    };
    auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto a = run(cpu, input, false), b = run(device, input, false);
    auto one = run(device, input, true), other = run(device, alt, false);
    auto precise = run(device, input, false, true);
    auto *traits = ggml_get_type_traits_cpu(type);
    const auto quant = traits->vec_dot_type;
    auto convert = ggml_get_type_traits_cpu(quant)->from_float;
    auto decode = ggml_get_type_traits(type)->to_float;
    check(convert && decode && traits->vec_dot, "quantization traits");
    std::vector<uint8_t> packed(ggml_row_size(quant, n));
    convert(input.data() + row_index * n, packed.data(), n);
    Floats dot(m), reference(m), w(n);
    for (int i = 0; i < m; i++) {
        auto *row = bytes.data() + i * ggml_row_size(type, n);
        traits->vec_dot(n, &dot[i], 0, row, 0, packed.data(), 0, 1);
        decode(row, w.data(), n);
        double sum = 0;
        for (int j = 0; j < n; j++)
            sum += double(w[j]) * input[row_index * n + j];
        reference[i] = float(sum);
    }
    return {{"weight_type", ggml_type_name(type)},
            {"cpu_rhs", ggml_type_name(quant)},
            {"cpu_vs_gpu", compare_signal(a, b)},
            {"cpu_vs_packed_dot", compare_signal(a, dot)},
            {"fp64_vs_cpu", compare_signal(reference, a)},
            {"fp64_vs_gpu", compare_signal(reference, b)},
            {"fp64_vs_gpu_f32acc", compare_signal(reference, precise)},
            {"channel_gpu_f32acc", precise[channel]},
            {"fp64_vs_gpu_single", compare_signal(reference, one)},
            {"gpu_batch_vs_single", compare_signal(b, one)},
            {"gpu_input_change", compare_signal(b, other)},
            {"row", row_index},
            {"channel", channel},
            {"channel_cpu", a[channel]},
            {"channel_gpu", b[channel]},
            {"channel_gpu_own_input", other[channel]},
            {"channel_reference", reference[channel]}};
}
