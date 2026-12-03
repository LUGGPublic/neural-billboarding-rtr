cmake_minimum_required(VERSION 3.13)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable Hot Reload for MSVC compilers if supported.
if (POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()

# Remove warning about FindBoost caused by OpenVDB
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()

project("neural-billboarding-rtr" VERSION 1.0.0)

set(MANDRILL_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

find_package(Vulkan REQUIRED COMPONENTS glslc)
include_directories(${Vulkan_INCLUDE_DIRS})
link_libraries(${Vulkan_LIBRARIES})

set(MANDRILL_EXCLUDE_APPS ON)
set(MANDRILL_BUILD_DOC OFF)
include_directories(Mandrill/src)
include_directories(Mandrill/src/External)
include_directories(Mandrill/submodules/glm)
include_directories(src)

add_subdirectory(Mandrill)
add_subdirectory(src)

# Download resources: terrain, sky and the trained models of the paper
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/res/clouds/cloud3.mlp")
    message(STATUS "Downloading Neural Billboarding for RTR resources...")
    include(FetchContent)
    FetchContent_Declare(nb_resources
        URL https://fileadmin.cs.lth.se/graphics/research/papers/2026/neural_billboarding_for_real_time_rendering/neural_billboarding_rtr_resources.zip
        URL_HASH SHA256=110e7bd62b05adc6707fac876f79549009f484d4d0e3a93bd8d014390d579afe
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/res"
        DOWNLOAD_EXTRACT_TIMESTAMP YES
    )
    FetchContent_MakeAvailable(nb_resources)
endif()
