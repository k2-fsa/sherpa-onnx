include_guard(GLOBAL)

# Copyright (c)  2020  Xiaomi Corporation (author: Fangjun Kuang)

function(download_openfst)
  include(FetchContent)

  set(openfst_URL  "https://github.com/csukuangfj/openfst/archive/refs/tags/v1.8.5-2026-11-21.tar.gz")
  set(openfst_HASH "SHA256=9ea090fd9b17cf4edfbc47ab49f0645d1b70eb48cd21047c1897509c379a9ef1")

  # If you don't have access to the Internet,
  # please pre-download it
  set(possible_file_locations
    $ENV{HOME}/Downloads/openfst-1.8.5-2026-11-21.tar.gz
    ${CMAKE_SOURCE_DIR}/openfst-1.8.5-2026-11-21.tar.gz
    ${CMAKE_BINARY_DIR}/openfst-1.8.5-2026-11-21.tar.gz
    /tmp/openfst-1.8.5-2026-11-21.tar.gz
    /star-fj/fangjun/download/github/openfst-1.8.5-2026-11-21.tar.gz
  )

  foreach(f IN LISTS possible_file_locations)
    if(EXISTS ${f})
      set(openfst_URL  "${f}")
      file(TO_CMAKE_PATH "${openfst_URL}" openfst_URL)
      break()
    endif()
  endforeach()

  set(HAVE_BIN OFF CACHE BOOL "" FORCE)
  set(HAVE_SCRIPT OFF CACHE BOOL "" FORCE)
  set(HAVE_COMPACT OFF CACHE BOOL "" FORCE)
  set(HAVE_COMPRESS OFF CACHE BOOL "" FORCE)
  set(HAVE_CONST OFF CACHE BOOL "" FORCE)
  set(HAVE_FAR ON CACHE BOOL "" FORCE)
  set(HAVE_GRM OFF CACHE BOOL "" FORCE)
  set(HAVE_PDT OFF CACHE BOOL "" FORCE)
  set(HAVE_MPDT OFF CACHE BOOL "" FORCE)
  set(HAVE_LINEAR OFF CACHE BOOL "" FORCE)
  set(HAVE_LOOKAHEAD ON CACHE BOOL "" FORCE)  # read olabel_lookahead fsts (vosk HCLr)
  set(HAVE_NGRAM ON CACHE BOOL "" FORCE)  # read ngram fsts (vosk Gr)
  set(HAVE_PYTHON OFF CACHE BOOL "" FORCE)
  set(HAVE_SPECIAL OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(openfst
    URL               ${openfst_URL}
    URL_HASH          ${openfst_HASH}
  )

  FetchContent_GetProperties(openfst)
  if(NOT openfst_POPULATED)
    message(STATUS "Downloading openfst from ${openfst_URL}")
    FetchContent_Populate(openfst)
  endif()
  message(STATUS "openfst is downloaded to ${openfst_SOURCE_DIR}")

  set(_build_shared_libs_bak ${BUILD_SHARED_LIBS})
  set(BUILD_SHARED_LIBS OFF)

  add_subdirectory(${openfst_SOURCE_DIR} ${openfst_BINARY_DIR} EXCLUDE_FROM_ALL)

  if(TARGET fst AND MSVC)
    # C4291: no matching operator delete for the placement operator new of
    # the pool allocators. That is intentional in openfst (pool-managed
    # memory), so silence it for its own target.
    target_compile_options(fst PRIVATE /wd4291)
  endif()

  if(_build_shared_libs_bak)
    set_target_properties(fst fstfar
      PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
    )
    set(BUILD_SHARED_LIBS ON)
  endif()

  set(openfst_SOURCE_DIR ${openfst_SOURCE_DIR} PARENT_SCOPE)

  set_target_properties(fst PROPERTIES OUTPUT_NAME "sherpa-onnx-fst")
  set_target_properties(fstfar PROPERTIES OUTPUT_NAME "sherpa-onnx-fstfar")
  set_target_properties(fstlookahead PROPERTIES OUTPUT_NAME "sherpa-onnx-fstlookahead")
  set_target_properties(fstngram PROPERTIES OUTPUT_NAME "sherpa-onnx-fstngram")

  if(NOT BUILD_SHARED_LIBS)
    install(TARGETS
      fst
      fstfar
      fstlookahead
      fstngram
    DESTINATION lib)
  endif()
endfunction()

download_openfst()
