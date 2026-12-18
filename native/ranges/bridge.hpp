#pragma once
#include <cstddef>
#include <cstdint>

constexpr size_t capacity = 10 << 20;
constexpr uint64_t version = 0x434f4e430002;
struct Frame {
    uint64_t magic, generation, request, sequence, op, type, rows, cols, bytes, first, end, aux;
};
static_assert(sizeof(Frame) == 96);
enum Op : uint64_t {
    Hello = 1,
    Inspect,
    Load,
    Tokenize,
    Forward,
    Reset,
    Unload,
    Shutdown,
    Transfer,
    Chat,
    Piece,
    LoadVulkan,
    LoadCuda,
    Scores,
    Budget,
    Usage,
    LocalArtifact,
    DeviceMemory,
    CountChat,
    ConfigureSampler
};
#ifdef _WIN32
#ifdef CONCORD_EXPORT
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __declspec(dllimport)
#endif
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API void *cc_create(const char *root) noexcept;
API int cc_call(void *state, Frame *frame, void *data) noexcept;
API void cc_destroy(void *state) noexcept;
