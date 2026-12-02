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

# Record the compiler's libstdc++ ABI in the installed C++ headers so
# consumers can check it before exchanging standard-library types.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(CheckCXXSourceCompiles)
  foreach(abi IN ITEMS 1 0)
    unset(SHERPA_ONNX_CXX11_ABI_MATCHES CACHE)
    check_cxx_source_compiles("
      #include <string>
      #if !defined(__GLIBCXX__) || !defined(_GLIBCXX_USE_CXX11_ABI) || _GLIBCXX_USE_CXX11_ABI != ${abi}
      #error Unsupported libstdc++ ABI
      #endif
      int main() { return 0; }
    " SHERPA_ONNX_CXX11_ABI_MATCHES)
    if(SHERPA_ONNX_CXX11_ABI_MATCHES)
      set(SHERPA_ONNX_CXX11_ABI ${abi})
      configure_file(cxx-api-build-config.h.in cxx-api-build-config.h @ONLY)
      install(FILES ${CMAKE_CURRENT_BINARY_DIR}/cxx-api-build-config.h
        DESTINATION include/sherpa-onnx/c-api)
      break()
    endif()
  endforeach()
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
