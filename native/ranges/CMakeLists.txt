cmake_minimum_required(VERSION 3.24)
project(concord_ranges LANGUAGES C CXX)
include(FetchContent)
# Release workers should never put the user's checkout in __FILE__.
get_filename_component(concord_root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
if(MSVC AND MSVC_VERSION GREATER_EQUAL 1930)
    string(REPLACE "/" "\\" windows_root "${concord_root}")
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/experimental:deterministic>"
                        "$<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${windows_root}=concord>")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-ffile-prefix-map=${concord_root}=concord>")
endif()
find_package(Git REQUIRED)
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(GGML_NATIVE OFF)
set(GGML_OPENMP OFF)
set(GGML_AVX ON)
set(GGML_AVX2 ON)
set(GGML_FMA ON)
set(GGML_F16C ON)
set(GGML_CCACHE OFF)
foreach(feature COMMON APP TOOLS TESTS EXAMPLES SERVER)
    set(LLAMA_BUILD_${feature} OFF)
endforeach()

# Never patch the M0 source tree. Refresh the extraction on a patch change.
set(patch "${CMAKE_CURRENT_SOURCE_DIR}/qwen2.patch")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch}")
file(SHA256 "${patch}" revision)
string(SUBSTRING "${revision}" 0 10 suffix)
FetchContent_Declare(range_llama
    SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/vendor-${suffix}"
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13382
    URL_HASH SHA256=2c859b4bb4ae0c6636b1ed207288c6b0991de154df0f192a33de1798c59877a6
    TLS_VERIFY ON
    PATCH_COMMAND ${CMAKE_COMMAND} -E env "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}"
        "${GIT_EXECUTABLE}" apply --no-index --whitespace=nowarn "${patch}")
FetchContent_MakeAvailable(range_llama)

add_executable(concord-ranges main.cpp)
target_compile_features(concord-ranges PRIVATE cxx_std_17)
target_include_directories(concord-ranges SYSTEM PRIVATE
    ${range_llama_SOURCE_DIR}/vendor ${range_llama_SOURCE_DIR}/src)
target_link_libraries(concord-ranges PRIVATE llama)
if(MSVC)
    target_compile_options(concord-ranges PRIVATE /W4 /utf-8)
    target_link_libraries(concord-ranges PRIVATE Psapi)
else()
    target_compile_options(concord-ranges PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Both entry points execute the same compiled dispatch and forward pass.

add_library(concord_bridge SHARED bridge.cpp)
target_compile_definitions(concord_bridge PRIVATE CONCORD_EXPORT NOMINMAX)
target_compile_features(concord_bridge PRIVATE cxx_std_17)
target_include_directories(concord_bridge SYSTEM PRIVATE
    ${range_llama_SOURCE_DIR}/vendor ${range_llama_SOURCE_DIR}/src)
target_link_libraries(concord_bridge PRIVATE llama)
if(WIN32)
    target_link_libraries(concord_bridge PRIVATE d3d11)
endif()
add_executable(concord-worker worker.cpp)
set_target_properties(concord-worker PROPERTIES BUILD_RPATH_USE_ORIGIN TRUE)
target_compile_features(concord-worker PRIVATE cxx_std_17)
target_link_libraries(concord-worker PRIVATE concord_bridge)
add_executable(concord-fault-worker EXCLUDE_FROM_ALL worker.cpp)
target_compile_features(concord-fault-worker PRIVATE cxx_std_17)
target_compile_definitions(concord-fault-worker PRIVATE CONCORD_FAULTS)
target_link_libraries(concord-fault-worker PRIVATE concord_bridge)
add_custom_target(concord-m2 DEPENDS concord-worker concord-fault-worker)

if(GGML_VULKAN OR GGML_CUDA)
    add_executable(concord-staging staging.cpp)
    target_compile_features(concord-staging PRIVATE cxx_std_17)
    target_include_directories(concord-staging SYSTEM PRIVATE
        ${range_llama_SOURCE_DIR}/vendor ${range_llama_SOURCE_DIR}/src)
    target_link_libraries(concord-staging PRIVATE llama)
    add_custom_target(concord-m4 DEPENDS concord-ranges concord-worker concord-staging)
endif()
