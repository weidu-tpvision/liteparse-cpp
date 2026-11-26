cmake_minimum_required(VERSION 3.20)
project(liteparse_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Model & Feature Options ───────────────────────────────────────────────
option(OCRIA_ENABLE_ALL    "Enable all ocria-nano script recognizers and router" OFF)
option(OCRIA_ENABLE_LATIN  "Enable Latin/Cyrillic/Greek recognizer (rec_latin.onnx)" ON)
option(OCRIA_ENABLE_CJK    "Enable CJK recognizer (rec_cjk.onnx)" OFF)
option(OCRIA_ENABLE_RTL    "Enable RTL Arabic/Hebrew recognizer (rec_rtl.onnx)" OFF)
option(OCRIA_ENABLE_WORLD  "Enable World-scripts recognizer (rec_world.onnx)" OFF)
option(OCRIA_ENABLE_ROUTER "Enable script router & 180-deg flip detector (router.onnx)" OFF)

option(OCRIA_ENABLE_ARCH_FLAGS "Enable architecture-specific optimization flags" ON)
option(OCRIA_BUILD_CLI         "Build the ocria_cli executable" ON)

if(OCRIA_ENABLE_ALL)
    set(OCRIA_ENABLE_LATIN  ON)
    set(OCRIA_ENABLE_CJK    ON)
    set(OCRIA_ENABLE_RTL    ON)
    set(OCRIA_ENABLE_WORLD  ON)
    set(OCRIA_ENABLE_ROUTER ON)
endif()

set(_NUM_SCRIPTS 0)
set(_ENABLED_SCRIPTS "")
if(OCRIA_ENABLE_LATIN)
    math(EXPR _NUM_SCRIPTS "${_NUM_SCRIPTS} + 1")
    list(APPEND _ENABLED_SCRIPTS "latin")
endif()
if(OCRIA_ENABLE_CJK)
    math(EXPR _NUM_SCRIPTS "${_NUM_SCRIPTS} + 1")
    list(APPEND _ENABLED_SCRIPTS "cjk")
endif()
if(OCRIA_ENABLE_RTL)
    math(EXPR _NUM_SCRIPTS "${_NUM_SCRIPTS} + 1")
    list(APPEND _ENABLED_SCRIPTS "rtl")
endif()
if(OCRIA_ENABLE_WORLD)
    math(EXPR _NUM_SCRIPTS "${_NUM_SCRIPTS} + 1")
    list(APPEND _ENABLED_SCRIPTS "world")
endif()

if(_NUM_SCRIPTS EQUAL 0)
    message(FATAL_ERROR "At least one OCRIA_ENABLE_{LATIN,CJK,RTL,WORLD} option must be ON.")
endif()

# Automatically enable router.onnx whenever 2+ script groups are compiled in
if(_NUM_SCRIPTS GREATER 1)
    set(OCRIA_ENABLE_ROUTER ON)
endif()

find_package(Threads REQUIRED)

# Normalize target architecture (supports Linux x86/x86_64, arm64/aarch64, arm32/armv7-a)
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _PROC)
set(OCRIA_ARCH_FLAGS "")
if(OCRIA_ENABLE_ARCH_FLAGS AND NOT CMAKE_CXX_FLAGS MATCHES "-march=")
    if(_PROC MATCHES "^(x86_64|amd64|i[3-6]86|x86)$")
        set(OCRIA_ARCH_FLAGS -O3)
    elseif(_PROC MATCHES "^(aarch64|arm64)$")
        set(OCRIA_ARCH_FLAGS -O3)
    elseif(_PROC MATCHES "^(arm|armv7|armv7l|armv7-a|arm32)")
        set(OCRIA_ARCH_FLAGS -O3 -march=armv7-a -mfpu=neon -mfloat-abi=hard)
    else()
        set(OCRIA_ARCH_FLAGS -O3)
    endif()
else()
    set(OCRIA_ARCH_FLAGS -O3)
endif()

message(STATUS "liteparse_cpp target: ${CMAKE_SYSTEM_PROCESSOR} | scripts: ${_ENABLED_SCRIPTS} | router: ${OCRIA_ENABLE_ROUTER}")

# Paths to ONNX Runtime headers and shared library
set(ORT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "Directory containing onnxruntime_c_api.h and onnxruntime_cxx_api.h")
set(ORT_LIB_PATH "" CACHE FILEPATH "Path to libonnxruntime shared library")

# Auto-discover host libonnxruntime.so only for native builds
if(NOT ORT_LIB_PATH AND NOT CMAKE_CROSSCOMPILING)
    set(_ORT_CANDIDATES
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib/libonnxruntime.so"
    )
    foreach(_cand IN LISTS _ORT_CANDIDATES)
        if(EXISTS "${_cand}")
            set(ORT_LIB_PATH "${_cand}")
            break()
        endif()
    endforeach()
endif()

if(NOT ORT_LIB_PATH)
    find_library(ORT_LIB_PATH NAMES onnxruntime)
endif()

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime headers not found in ${ORT_INCLUDE_DIR}. "
        "Run `python3 scripts/fetch_headers.py --with-runtime` or pass -DORT_INCLUDE_DIR=/path/to/include")
endif()

if(NOT ORT_LIB_PATH)
    message(FATAL_ERROR
        "libonnxruntime.so not found for ${CMAKE_SYSTEM_PROCESSOR}. "
        "Pass -DORT_LIB_PATH=/path/to/libonnxruntime.so (or for native Linux x86_64/aarch64, "
        "run `python3 scripts/fetch_headers.py --with-runtime`).")
endif()

get_filename_component(ORT_LIB_DIR "${ORT_LIB_PATH}" DIRECTORY)

set(OCRIA_SOURCES
    src/img_ops.cpp
    src/ort_session.cpp
    src/detector.cpp
    src/recognizer.cpp
    src/ocria_latin.cpp
)
if(OCRIA_ENABLE_ROUTER)
    list(APPEND OCRIA_SOURCES src/router.cpp)
endif()

add_library(ocria_latin STATIC ${OCRIA_SOURCES})

if(OCRIA_ENABLE_LATIN)
    target_compile_definitions(ocria_latin PRIVATE OCRIA_HAS_LATIN=1)
endif()
if(OCRIA_ENABLE_CJK)
    target_compile_definitions(ocria_latin PRIVATE OCRIA_HAS_CJK=1)
endif()
if(OCRIA_ENABLE_RTL)
    target_compile_definitions(ocria_latin PRIVATE OCRIA_HAS_RTL=1)
endif()
if(OCRIA_ENABLE_WORLD)
    target_compile_definitions(ocria_latin PRIVATE OCRIA_HAS_WORLD=1)
endif()
if(OCRIA_ENABLE_ROUTER)
    target_compile_definitions(ocria_latin PRIVATE OCRIA_HAS_ROUTER=1)
endif()

target_include_directories(ocria_latin
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ORT_INCLUDE_DIR}
)

target_compile_options(ocria_latin PRIVATE ${OCRIA_ARCH_FLAGS} -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(ocria_latin PUBLIC "${ORT_LIB_PATH}" Threads::Threads m)

if(OCRIA_BUILD_CLI)
    add_executable(ocria_cli src/main.cpp)
    target_include_directories(ocria_cli PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    )
    target_compile_options(ocria_cli PRIVATE ${OCRIA_ARCH_FLAGS} -Wall -Wextra)
    target_link_libraries(ocria_cli PRIVATE ocria_latin)

    if(CMAKE_CROSSCOMPILING)
        set_target_properties(ocria_cli PROPERTIES
            BUILD_RPATH "$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    else()
        if(EXISTS "${ORT_LIB_PATH}")
            file(CREATE_LINK "${ORT_LIB_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/libonnxruntime.so.1" SYMBOLIC)
        endif()
        set_target_properties(ocria_cli PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${ORT_LIB_DIR};$ORIGIN"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()

    include(CTest)
    if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
        add_test(
            NAME smoke_receipt
            COMMAND ocria_cli
                "${CMAKE_CURRENT_SOURCE_DIR}/models/ocria-nano"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/receipt.png"
                --threads 2
        )
        set_tests_properties(smoke_receipt PROPERTIES
            PASS_REGULAR_EXPRESSION "SUM \\$94,75"
        )
    endif()
endif()
