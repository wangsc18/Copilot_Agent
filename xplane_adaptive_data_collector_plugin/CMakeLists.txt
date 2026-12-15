cmake_minimum_required(VERSION 3.16)
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()
project(CoPilotAdaptiveDataCollector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
    message(FATAL_ERROR "The first adaptive collector release supports Windows x64 only.")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "The adaptive collector must be built for x64.")
endif()

set(XPLANE_SDK_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../xplane_data_collector_plugin/SDK"
    CACHE PATH "Path containing X-Plane SDK CHeaders and Libraries")

set(JSON_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann/json.hpp")
if(NOT EXISTS "${JSON_HEADER}")
    message(FATAL_ERROR "Missing pinned dependency: ${JSON_HEADER}")
endif()

add_library(adaptive_collector_core STATIC
    src/AudioCapture.cpp
    src/CommandPhase.cpp
    src/FfmpegRecorder.cpp
    src/Profile.cpp
    src/SessionWriter.cpp
    src/SessionClock.cpp
    src/Sha256.cpp
    src/VideoCapture.cpp
    src/VideoConfig.cpp
    src/VideoTranscoder.cpp
    src/XPlaneVersion.cpp
)
target_include_directories(adaptive_collector_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)
target_compile_definitions(adaptive_collector_core PRIVATE
    NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00
)
target_compile_options(adaptive_collector_core PRIVATE /utf-8 /W4 /permissive-)
target_link_libraries(adaptive_collector_core PUBLIC bcrypt ole32 uuid)
set_target_properties(adaptive_collector_core PROPERTIES
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
)

add_executable(audio_capture_probe src/AudioCaptureProbe.cpp)
target_compile_definitions(audio_capture_probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(audio_capture_probe PRIVATE /utf-8 /W4 /permissive-)
target_link_libraries(audio_capture_probe PRIVATE adaptive_collector_core)
set_target_properties(audio_capture_probe PROPERTIES
    OUTPUT_NAME AudioCaptureProbe
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build_output/AudioCaptureProbe
)

add_executable(video_finalizer src/VideoFinalizer.cpp)
target_compile_definitions(video_finalizer PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(video_finalizer PRIVATE /utf-8 /W4 /permissive-)
target_link_libraries(video_finalizer PRIVATE adaptive_collector_core)
set_target_properties(video_finalizer PROPERTIES
    OUTPUT_NAME CoPilotVideoFinalizer
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build_output/CoPilotVideoFinalizer
)

set(SDK_HEADERS "${XPLANE_SDK_ROOT}/CHeaders")
set(SDK_LIBS "${XPLANE_SDK_ROOT}/Libraries/Win")
if(NOT EXISTS "${SDK_HEADERS}/XPLM/XPLMPlugin.h" OR NOT EXISTS "${SDK_LIBS}/XPLM_64.lib")
    message(FATAL_ERROR "Invalid XPLANE_SDK_ROOT: ${XPLANE_SDK_ROOT}")
endif()

add_library(copilot_adaptive_data_collector SHARED
    src/AdaptiveDataCollectorPlugin.cpp
    src/MicrophonePanel.cpp
)
add_dependencies(copilot_adaptive_data_collector video_finalizer)
target_include_directories(copilot_adaptive_data_collector PRIVATE
    "${SDK_HEADERS}/XPLM"
    "${SDK_HEADERS}/Widgets"
)
target_compile_definitions(copilot_adaptive_data_collector PRIVATE
    IBM=1 XPLM200=1 XPLM210=1 XPLM300=1 NOMINMAX WIN32_LEAN_AND_MEAN
)
target_compile_options(copilot_adaptive_data_collector PRIVATE /utf-8 /W4 /permissive-)
target_link_directories(copilot_adaptive_data_collector PRIVATE "${SDK_LIBS}")
target_link_libraries(copilot_adaptive_data_collector PRIVATE adaptive_collector_core XPLM_64 comctl32 user32 gdi32)
set_target_properties(copilot_adaptive_data_collector PROPERTIES
    PREFIX ""
    SUFFIX ".xpl"
    OUTPUT_NAME "win"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build_output/CoPilotAdaptiveDataCollector/64"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build_output/CoPilotAdaptiveDataCollector/64"
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
)

add_library(adaptive_manager_core STATIC
    src/AudioCapture.cpp
    src/ManagerCore.cpp
    src/SessionClock.cpp
    src/Sha256.cpp
    src/VideoCapture.cpp
    src/VideoConfig.cpp
    src/VideoTranscoder.cpp
    src/XPlaneMoviePreferences.cpp
)
target_include_directories(adaptive_manager_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_definitions(adaptive_manager_core PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(adaptive_manager_core PRIVATE /utf-8 /W4 /permissive-)
target_link_libraries(adaptive_manager_core PUBLIC bcrypt ole32 uuid)
set_target_properties(adaptive_manager_core PROPERTIES
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
)

add_executable(copilot_collector_manager WIN32 src/CollectorManagerApp.cpp)
target_compile_definitions(copilot_collector_manager PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_compile_options(copilot_collector_manager PRIVATE /utf-8 /W4 /permissive-)
target_link_libraries(copilot_collector_manager PRIVATE
    adaptive_manager_core comctl32 ole32 shell32 user32
)
set_target_properties(copilot_collector_manager PROPERTIES
    OUTPUT_NAME CoPilotCollectorManager
    MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build_output/CoPilotCollectorManager
)

include(CTest)
if(BUILD_TESTING)
    add_executable(auto_capture_tests tests/AutoCaptureTests.cpp)
    target_compile_options(auto_capture_tests PRIVATE /utf-8 /W4 /permissive-)
    target_link_libraries(auto_capture_tests PRIVATE adaptive_collector_core)
    set_target_properties(auto_capture_tests PROPERTIES
        MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    )
    add_test(NAME auto_capture_tests COMMAND auto_capture_tests)

    add_executable(adaptive_collector_core_tests tests/CoreTests.cpp)
    target_compile_options(adaptive_collector_core_tests PRIVATE /utf-8 /W4 /permissive-)
    target_compile_definitions(adaptive_collector_core_tests PRIVATE
        ADAPTIVE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(adaptive_collector_core_tests PRIVATE adaptive_collector_core)
    set_target_properties(adaptive_collector_core_tests PROPERTIES
        MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    )
    add_test(NAME adaptive_collector_core_tests COMMAND adaptive_collector_core_tests)

    add_executable(adaptive_manager_core_tests tests/ManagerCoreTests.cpp)
    target_compile_options(adaptive_manager_core_tests PRIVATE /utf-8 /W4 /permissive-)
    target_compile_definitions(adaptive_manager_core_tests PRIVATE
        ADAPTIVE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
        NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE
    )
    target_link_libraries(adaptive_manager_core_tests PRIVATE adaptive_manager_core)
    set_target_properties(adaptive_manager_core_tests PROPERTIES
        MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    )
    add_test(NAME adaptive_manager_core_tests COMMAND adaptive_manager_core_tests)

    add_executable(video_transcoder_tests tests/VideoTranscoderTests.cpp)
    target_compile_options(video_transcoder_tests PRIVATE /utf-8 /W4 /permissive-)
    target_compile_definitions(video_transcoder_tests PRIVATE
        ADAPTIVE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE
    )
    target_link_libraries(video_transcoder_tests PRIVATE adaptive_collector_core)
    set_target_properties(video_transcoder_tests PROPERTIES
        MSVC_RUNTIME_LIBRARY MultiThreaded$<$<CONFIG:Debug>:Debug>
    )
    add_test(NAME video_transcoder_tests COMMAND video_transcoder_tests)
endif()
