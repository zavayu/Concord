#include <windows.h>
#include <cstdio>
#include <cstdint>

extern "C" void transform(float*, unsigned);

int main() {
    uintptr_t mapping, request, response;
    unsigned capacity;
    if (scanf_s("%llu %llu %llu %u", &mapping, &request, &response, &capacity) != 4)
        return 1;
    auto words = static_cast<unsigned*>(MapViewOfFile(
        HANDLE(mapping), FILE_MAP_ALL_ACCESS, 0, 0, 64 + size_t(capacity)*4));
    if (!words) return 2;
    while (WaitForSingleObject(HANDLE(request), 30000) == WAIT_OBJECT_0) {
        const unsigned count = words[0];
        if (count == UINT_MAX) break;
        if (count > capacity) return 3;
        transform(reinterpret_cast<float*>(words + 16), count);
        words[2] = words[1];
        if (!SetEvent(HANDLE(response))) return 4;
    }
    UnmapViewOfFile(words);
    return 0;
}
