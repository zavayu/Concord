// Same object file in the worker and the Rust executable. Synthetic FP32 pass.
extern "C" void transform(float* data, unsigned count) {
    for (unsigned i = 0; i < count; ++i)
        data[i] = data[i] * 2.0f + 1.0f;
}
