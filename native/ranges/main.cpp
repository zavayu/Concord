#include "stage.hpp"
#include <iostream>
using namespace concord;
int main(int argc, char **argv) {
    try {
        check(argc == 3, "path cut");
        llama_backend_init();
        int cut = std::stoi(argv[2]);
        Stage first(argv[1], {0, cut}, 1024 * MiB);
        auto a = first.forward({12, 15, 17});
        Stage second(argv[1], {cut, 24}, 1024 * MiB);
        auto z = second.forward({}, a);
        std::cout << first.telemetry << "\n" << second.telemetry << "\n" << z[0] << "\n";
    } catch (std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
