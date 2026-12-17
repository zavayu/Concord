#include "bridge.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#ifdef CONCORD_FAULTS
#include <thread>
#include <string>
#endif
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

int main() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    uint64_t handle;
    if (std::fread(&handle, sizeof(handle), 1, stdin) != 1)
        return 1;
#ifdef _WIN32
    auto mapping = reinterpret_cast<HANDLE>(handle);
    void *slot = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, capacity);
    CloseHandle(mapping);
    if (!slot)
        return 2;
#else
    struct stat st{};
    if (fstat(int(handle), &st) || st.st_size != capacity)
        return 2;
    void *slot = mmap(nullptr, capacity, PROT_READ | PROT_WRITE, MAP_SHARED, int(handle), 0);
    close(int(handle));
    if (slot == MAP_FAILED)
        return 2;
#endif
    std::unique_ptr<void, decltype(&cc_destroy)> state(cc_create("."), cc_destroy);
    if (!state)
        return 3;
    Frame f{};
    while (std::fread(&f, sizeof(f), 1, stdin) == 1) {
        bool stop = f.op == Shutdown;
#ifdef CONCORD_FAULTS
        const auto mode = std::getenv("CONCORD_TEST_FAULT");
        std::string fault = f.op == Forward && mode ? mode : "";
        if (fault == "hang")
            std::this_thread::sleep_for(std::chrono::seconds(60));
        if (fault == "crash")
            std::_Exit(97);
#endif
        if (cc_call(state.get(), &f, slot))
            return 4;
#ifdef CONCORD_FAULTS
        if (fault == "partial") {
            std::fwrite(&f, 7, 1, stdout);
            std::fflush(stdout);
            return 98;
        }
        if (fault == "stale")
            --f.generation;
        if (fault == "shape")
            f.bytes = capacity + 1;
        if (fault == "reuse")
            --f.sequence;
#endif
        if (std::fwrite(&f, sizeof(f), 1, stdout) != 1 || std::fflush(stdout))
            return 5;
        if (stop)
            return 0;
    }
    return 6;
}
