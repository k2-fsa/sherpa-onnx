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

# Record the libstdc++ ABI used for this build in an installed header, so
# that callers built with the other ABI fail at compile time.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckCXXSourceCompiles)
  foreach(abi 0 1)
    check_cxx_source_compiles("
      #include <string>
      #if !defined(_GLIBCXX_USE_CXX11_ABI) || _GLIBCXX_USE_CXX11_ABI != ${abi}
      #error
      #endif
      int main() { return 0; }" SHERPA_ONNX_LIBSTDCXX_ABI_${abi})
  endforeach()

  # If neither matches (not libstdc++), the header checks nothing.
  set(SHERPA_ONNX_CHECK_CXX11_ABI OFF)
  if(SHERPA_ONNX_LIBSTDCXX_ABI_0)
    set(SHERPA_ONNX_CHECK_CXX11_ABI ON)
    set(SHERPA_ONNX_CXX11_ABI 0)
  elseif(SHERPA_ONNX_LIBSTDCXX_ABI_1)
    set(SHERPA_ONNX_CHECK_CXX11_ABI ON)
    set(SHERPA_ONNX_CXX11_ABI 1)
  endif()

  configure_file(cxx-api-build-config.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/cxx-api-build-config.h)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cxx-api-build-config.h
    DESTINATION include/sherpa-onnx/c-api)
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
