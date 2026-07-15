cmake_minimum_required(VERSION 3.16)
project(XPlaneDataCollectorPlugin)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PLUGIN_NAME "CoPilotDataCollector")
set(PLUGIN_TARGET "copilot_data_collector")

# Modern X-Plane SDK 3.0+ (XPLM300) for pop-out windows. The SDK lives at
# <plugin>/SDK (CHeaders + Libraries). See README for how to obtain it.
set(SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/SDK/CHeaders")

include_directories(
    "${SDK_ROOT}/XPLM"
    "${SDK_ROOT}/Widgets"
)

if(WIN32)
    add_definitions(-DIBM=1 -DXPLM200=1 -DXPLM210=1 -DXPLM300=1)
elseif(APPLE)
    add_definitions(-DAPL=1 -DXPLM200=1 -DXPLM210=1 -DXPLM300=1)
else()
    add_definitions(-DLIN=1 -DXPLM200=1 -DXPLM210=1 -DXPLM300=1)
endif()

add_library(${PLUGIN_TARGET} SHARED
    src/DataCollectorPlugin.cpp
)

if(MSVC)
    target_compile_options(${PLUGIN_TARGET} PRIVATE /utf-8)
endif()

set_target_properties(${PLUGIN_TARGET} PROPERTIES
    PREFIX ""
    SUFFIX ".xpl"
    OUTPUT_NAME "win"
)

if(WIN32)
    target_link_directories(${PLUGIN_TARGET} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/SDK/Libraries/Win"
    )
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        target_link_libraries(${PLUGIN_TARGET} PRIVATE XPLM_64)
    else()
        target_link_libraries(${PLUGIN_TARGET} PRIVATE XPLM)
    endif()
endif()

set(PLUGIN_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build_output/${PLUGIN_NAME}/64")
set_target_properties(${PLUGIN_TARGET} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PLUGIN_OUTPUT_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${PLUGIN_OUTPUT_DIR}"
)
