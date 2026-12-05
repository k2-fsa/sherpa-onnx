include_directories(${PROJECT_SOURCE_DIR})
add_library(sherpa-onnx-c-api c-api.cc)
target_link_libraries(sherpa-onnx-c-api sherpa-onnx-core)
target_include_directories(sherpa-onnx-c-api PUBLIC ${PROJECT_SOURCE_DIR})

if(BUILD_SHARED_LIBS)
  target_compile_definitions(sherpa-onnx-c-api PUBLIC SHERPA_ONNX_BUILD_SHARED_LIBS=1)
  target_compile_definitions(sherpa-onnx-c-api PUBLIC SHERPA_ONNX_BUILD_MAIN_LIB=1)
endif()

add_library(sherpa-onnx-cxx-api cxx-api.cc)
target_link_libraries(sherpa-onnx-cxx-api sherpa-onnx-c-api)
target_include_directories(sherpa-onnx-cxx-api PUBLIC ${PROJECT_SOURCE_DIR})

# Compile the ABI marker with the library's configuration and target flags.
# Keep the marker in native object code so static LTO archives can be read too.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(sherpa-onnx-cxx-api PRIVATE cxx-api-build-config.cc)
  set_source_files_properties(cxx-api-build-config.cc PROPERTIES
    COMPILE_OPTIONS -fno-lto)
  if(BUILD_SHARED_LIBS)
    # Preserve the hidden marker when the linker garbage-collects sections.
    target_link_options(sherpa-onnx-cxx-api PRIVATE
      "LINKER:--undefined=sherpa_onnx_cxx_api_libstdcxx_abi")
  endif()

  configure_file(install-cxx-api-build-config.cmake.in
    install-cxx-api-build-config.cmake @ONLY)
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/install-cxx-api-build-config-$<CONFIG>.cmake"
    INPUT "${CMAKE_CURRENT_BINARY_DIR}/install-cxx-api-build-config.cmake")
  install(SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/install-cxx-api-build-config-$<CONFIG>.cmake")
endif()

if(ANDROID OR (UNIX AND NOT APPLE))
  set_target_properties(sherpa-onnx-c-api PROPERTIES
    LINK_FLAGS "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/sherpa-onnx-symbols-c.lds"
  )
elseif(APPLE)
  set_target_properties(sherpa-onnx-c-api PROPERTIES
    LINK_FLAGS "-Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/sherpa-onnx-symbols-c.exp"
  )
endif()

install(
  TARGETS
    sherpa-onnx-c-api
    sherpa-onnx-cxx-api
  DESTINATION
    lib
)

install(
  FILES
    c-api.h
    cxx-api.h
  DESTINATION
    include/sherpa-onnx/c-api
)
