# Defines the MY_BLAS_INTERFACE target (BLAS + LAPACK + LAPACKE).
# Selected by the USE_OPENBLAS_BREW and USE_MKL_LIB options.
# Included from the top-level CMakeLists.txt; runs in its scope.

include(CheckFunctionExists)
include(CMakePushCheckState)

add_library(MY_BLAS_INTERFACE INTERFACE)

# On Cray PE, the CC/cc wrappers link the correct cray-libsci variant
# (serial/_mp/_mpi/_mpi_mp) automatically. Running FindBLAS/FindLAPACK there
# adds a second, mismatched libsci and triggers
# "[CRAYBLAS_WARNING] Application linked against multiple cray-libsci libraries".
if (DEFINED ENV{CRAYPE_VERSION} AND DEFINED ENV{CRAY_LIBSCI_VERSION})
    set(_cray_libsci_default ON)
else()
    set(_cray_libsci_default OFF)
endif()
option(USE_CRAY_LIBSCI "Rely on Cray compiler wrappers for libsci" ${_cray_libsci_default})

if (USE_CRAY_LIBSCI)
    message(STATUS "Using cray-libsci via compiler wrappers (no explicit BLAS/LAPACK link)")
elseif (USE_OPENBLAS_BREW)
    # set(ENV{CMAKE_PREFIX_PATH} "/opt/homebrew/opt/openblas")
    # set(BLA_VENDOR OpenBLAS)
    set(ENV{PKG_CONFIG_PATH} "/opt/homebrew/opt/openblas/lib/pkgconfig")
    pkg_check_modules(BLAS REQUIRED openblas)

    target_compile_options(MY_BLAS_INTERFACE INTERFACE ${BLAS_CFLAGS})
    target_link_directories(MY_BLAS_INTERFACE INTERFACE ${BLAS_LIBRARY_DIRS})
    target_link_libraries(MY_BLAS_INTERFACE INTERFACE ${BLAS_LIBRARIES})
else()
    find_package(BLAS REQUIRED)
    find_package(LAPACK REQUIRED)
    set(MY_LAPACKE_LIB "")

    if(BLAS_LIBRARIES MATCHES "mkl")
        add_definitions(-DUSE_MKL)
        find_package(MKL CONFIG REQUIRED PATHS $ENV{MKLROOT})
        message(STATUS "Imported oneMKL targets: ${MKL_IMPORTED_TARGETS}")

        target_compile_options(MY_BLAS_INTERFACE INTERFACE
            $<TARGET_PROPERTY:MKL::MKL,INTERFACE_COMPILE_OPTIONS>)
        target_include_directories(MY_BLAS_INTERFACE INTERFACE
            $<TARGET_PROPERTY:MKL::MKL,INTERFACE_INCLUDE_DIRECTORIES>)
        target_link_libraries(MY_BLAS_INTERFACE INTERFACE $<LINK_ONLY:MKL::MKL>)
    elseif(BLAS_LIBRARIES MATCHES "Accelerate")
        message(STATUS "Using Accelerate framework")
        add_definitions(-DUSE_ACCELERATE)
        add_definitions(-DACCELERATE_NEW_LAPACK)
    endif()

    # FindLAPACK does not cover the C interface (LAPACKE). Some builds
    # (e.g. Homebrew/conda OpenBLAS) bundle it; Debian/Ubuntu ship it separately.
    cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
        check_function_exists(LAPACKE_dsyevr LAPACK_HAS_LAPACKE)
    cmake_pop_check_state()

    if (NOT LAPACK_HAS_LAPACKE)
        find_library(LAPACKE_LIBRARY NAMES lapacke REQUIRED)
        find_path(LAPACKE_INCLUDE_DIR NAMES lapacke.h
                  PATH_SUFFIXES openblas lapacke)
        message(STATUS "Found LAPACKE: ${LAPACKE_LIBRARY}")
        set(MY_LAPACKE_LIB ${LAPACKE_LIBRARY})
        if (LAPACKE_INCLUDE_DIR)
            target_include_directories(MY_BLAS_INTERFACE INTERFACE ${LAPACKE_INCLUDE_DIR})
        endif()
    endif()

    # lapacke must precede LAPACK on the link line
    target_link_libraries(MY_BLAS_INTERFACE INTERFACE
        ${MY_LAPACKE_LIB} LAPACK::LAPACK BLAS::BLAS)
endif()
