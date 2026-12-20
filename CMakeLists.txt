cmake_minimum_required(VERSION 3.22)

project(AIAutoPanVST VERSION 1.0.0.13 LANGUAGES C CXX)

include(CTest)

option(SMARTASS_BUILD_DEMO_TARGET "Build separate 14-day expiring Demo VST3 & Standalone alongside Full version" ON)
option(SMARTASS_ENABLE_HOSTED_VST3_TESTS "Register the hosted VST3 integration test" OFF)
set(SMARTASS_AAX_SDK_PATH "" CACHE PATH "Path to the Avid AAX SDK; when set, an AAX build is added (the SDK is not distributed here)")

set(SMARTASS_PLUGIN_FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND SMARTASS_PLUGIN_FORMATS AU)
endif()
if(SMARTASS_AAX_SDK_PATH)
    if(NOT EXISTS "${SMARTASS_AAX_SDK_PATH}")
        message(FATAL_ERROR "SMARTASS_AAX_SDK_PATH does not exist: ${SMARTASS_AAX_SDK_PATH}")
    endif()
    list(APPEND SMARTASS_PLUGIN_FORMATS AAX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Add local JUCE 8
add_subdirectory(third_party/JUCE)
if(SMARTASS_AAX_SDK_PATH)
    juce_set_aax_sdk_path("${SMARTASS_AAX_SDK_PATH}")
endif()

juce_add_plugin(AIAutoPanVST
    COMPANY_NAME "Grouvya!"
    BUNDLE_ID "com.grouvya.smartassvst"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE Grvy
    PLUGIN_CODE Smrt
    FORMATS ${SMARTASS_PLUGIN_FORMATS}
    PRODUCT_NAME "Smartass VST"
    ICON_BIG "${CMAKE_CURRENT_SOURCE_DIR}/Resources/SmartassVST_Icon.png"
    ICON_SMALL "${CMAKE_CURRENT_SOURCE_DIR}/Resources/SmartassVST_Icon.png"
    VST3_CATEGORIES "Fx" "Spatial"
)

juce_add_binary_data(SmartassAssets
    SOURCES
        Resources/SmartassVST_Icon.png
)

target_sources(AIAutoPanVST
    PRIVATE
        Source/PluginProcessor.cpp
        Source/PluginEditor.cpp
)

target_include_directories(AIAutoPanVST
    PRIVATE
        Source
)

target_compile_definitions(AIAutoPanVST
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_DISPLAY_SPLASH_SCREEN=0
        JUCE_DIRECT2D=0
        SMARTASS_DEMO_VERSION=0
)

target_link_libraries(AIAutoPanVST
    PRIVATE
        SmartassAssets
        juce::juce_audio_utils
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

if(SMARTASS_BUILD_DEMO_TARGET)
    juce_add_plugin(AIAutoPanVSTDemo
        COMPANY_NAME "Grouvya!"
        BUNDLE_ID "com.grouvya.smartassvstdemo"
        IS_SYNTH FALSE
        NEEDS_MIDI_INPUT FALSE
        NEEDS_MIDI_OUTPUT FALSE
        IS_MIDI_EFFECT FALSE
        EDITOR_WANTS_KEYBOARD_FOCUS TRUE
        COPY_PLUGIN_AFTER_BUILD FALSE
        PLUGIN_MANUFACTURER_CODE Grvy
        PLUGIN_CODE SmrD
        FORMATS ${SMARTASS_PLUGIN_FORMATS}
        PRODUCT_NAME "Smartass VST Demo"
        ICON_BIG "${CMAKE_CURRENT_SOURCE_DIR}/Resources/SmartassVST_Icon.png"
        ICON_SMALL "${CMAKE_CURRENT_SOURCE_DIR}/Resources/SmartassVST_Icon.png"
        VST3_CATEGORIES "Fx" "Spatial"
    )

    target_sources(AIAutoPanVSTDemo
        PRIVATE
            Source/PluginProcessor.cpp
            Source/PluginEditor.cpp
    )

    target_include_directories(AIAutoPanVSTDemo
        PRIVATE
            Source
    )

    target_compile_definitions(AIAutoPanVSTDemo
        PUBLIC
            JUCE_WEB_BROWSER=0
            JUCE_USE_CURL=0
            JUCE_VST3_CAN_REPLACE_VST2=0
            JUCE_DISPLAY_SPLASH_SCREEN=0
            JUCE_DIRECT2D=0
            SMARTASS_DEMO_VERSION=1
    )

    target_link_libraries(AIAutoPanVSTDemo
        PRIVATE
            SmartassAssets
            juce::juce_audio_utils
            juce::juce_dsp
        PUBLIC
            juce::juce_recommended_config_flags
            juce::juce_recommended_lto_flags
            juce::juce_recommended_warning_flags
    )
endif()

if(WIN32)
    foreach(plugin_target IN ITEMS AIAutoPanVST AIAutoPanVSTDemo)
        if(TARGET ${plugin_target}_rc_lib)
            get_target_property(juce_code_dir ${plugin_target} JUCE_GENERATED_SOURCES_DIRECTORY)
            get_target_property(juce_info_file ${plugin_target} JUCE_INFO_FILE)
            # JUCE's generated resource must be rebuilt when project metadata changes.
            add_custom_command(
                OUTPUT "${juce_code_dir}/${plugin_target}_resources.rc"
                APPEND DEPENDS "${juce_info_file}"
            )
        endif()
    endforeach()
endif()

# Standalone unit test for AI classifier & multi-track solver
add_executable(AutoMixTelemetryTests Tests/AutoMixTelemetryTests.cpp)
target_include_directories(AutoMixTelemetryTests PRIVATE Source)

add_executable(AIAutoPanTests
    Tests/SolverTests.cpp
)

target_include_directories(AIAutoPanTests
    PRIVATE
        Source
)
target_compile_definitions(AIAutoPanTests
    PRIVATE
        SMARTASS_DEMO_VERSION=0
        AIAUTOPAN_TEST_ACCESS=1
)
target_link_libraries(AIAutoPanTests
    PRIVATE
        juce::juce_audio_basics
        juce::juce_audio_formats
        juce::juce_dsp
)
if(MSVC)
    target_link_options(AIAutoPanTests PRIVATE "/STACK:8388608")
endif()

add_executable(RenderScreenshots EXCLUDE_FROM_ALL
    Tests/RenderScreenshots.cpp
    Source/PluginProcessor.cpp
    Source/PluginEditor.cpp
)
target_include_directories(RenderScreenshots PRIVATE Source)
target_compile_definitions(RenderScreenshots PRIVATE
    JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_DISPLAY_SPLASH_SCREEN=0 JUCE_DIRECT2D=0
    JucePlugin_Name="Smartass VST"
    SMARTASS_DEMO_VERSION=0
    AIAUTOPAN_TEST_ACCESS=1
)
target_link_libraries(RenderScreenshots PRIVATE
    SmartassAssets
    juce::juce_audio_utils
    juce::juce_dsp
)

add_executable(HostedVst3Tests EXCLUDE_FROM_ALL Tests/HostedVst3Tests.cpp)
target_compile_definitions(HostedVst3Tests PRIVATE
    JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_DIRECT2D=0)
target_link_libraries(HostedVst3Tests PRIVATE juce::juce_audio_utils)

add_executable(SmartassBatchCLI Tools/SmartassBatchCLI.cpp)
target_include_directories(SmartassBatchCLI PRIVATE Source)
target_compile_definitions(SmartassBatchCLI PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(SmartassBatchCLI PRIVATE
    juce::juce_audio_utils
    juce::juce_dsp
    juce::juce_recommended_config_flags
    juce::juce_recommended_warning_flags
)

add_executable(InputFuzzTests Tests/InputFuzzTests.cpp)
target_include_directories(InputFuzzTests PRIVATE Source)
target_compile_definitions(InputFuzzTests PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(InputFuzzTests PRIVATE juce::juce_audio_utils juce::juce_dsp)

# Mix-intelligence units (learned roles, closed-loop planning, explainer, section levels, group masking)
# and a golden-audio regression that renders deterministic synthetic stems end to end.
foreach(mix_test MixIntelligenceTests GoldenMixTests)
    add_executable(${mix_test} Tests/${mix_test}.cpp)
    target_include_directories(${mix_test} PRIVATE Source)
    target_compile_definitions(${mix_test} PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
    target_link_libraries(${mix_test} PRIVATE juce::juce_audio_utils juce::juce_dsp)
endforeach()
if(MSVC)
    target_link_options(MixIntelligenceTests PRIVATE "/STACK:8388608")
    target_link_options(GoldenMixTests PRIVATE "/STACK:8388608")
endif()

if(BUILD_TESTING)
    add_test(NAME AutoMixTelemetryTests COMMAND AutoMixTelemetryTests)
    add_test(NAME AIAutoPanTests COMMAND AIAutoPanTests)
    add_test(NAME RenderScreenshots COMMAND RenderScreenshots)
    add_test(NAME SmartassBatchCLIHelp COMMAND SmartassBatchCLI --help)
    set_tests_properties(SmartassBatchCLIHelp PROPERTIES PASS_REGULAR_EXPRESSION "SmartassBatchCLI")
    add_test(NAME InputFuzzTests COMMAND InputFuzzTests)
    add_test(NAME MixIntelligenceTests COMMAND MixIntelligenceTests)
    add_test(NAME GoldenMixTests COMMAND GoldenMixTests)
    if(SMARTASS_ENABLE_HOSTED_VST3_TESTS)
        add_test(NAME HostedVst3Tests
                 COMMAND HostedVst3Tests "$<TARGET_FILE:AIAutoPanVST_VST3>")
    endif()
endif()

# Private offline Ed25519 license key generator CLI + native GUI for Grouvya! (not bundled in public installers)
add_executable(SmartassKeygen
    Tools/SmartassKeygen.cpp
)
target_include_directories(SmartassKeygen PRIVATE Source)
target_link_libraries(SmartassKeygen PRIVATE juce::juce_core)

if(WIN32)
    add_executable(SmartassKeygenGUI WIN32
        Tools/SmartassKeygenGUI.cpp
    )
    target_include_directories(SmartassKeygenGUI PRIVATE Source)
    target_link_libraries(SmartassKeygenGUI PRIVATE juce::juce_core user32 gdi32)
endif()
