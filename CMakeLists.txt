cmake_minimum_required(VERSION 3.18)
enable_testing()
project(lyspeq)

option(ENABLE_OPENMP "Enable OpenMP" ON)
option(ENABLE_MPI "Enable MPI" ON)
option(USE_OPENBLAS_BREW "Use OpenBlas brew" OFF)
option(DEBUG "Compile with debugging options" OFF)
option(USE_SPHERICAL_DISTANCES "Use spherical distances in 3D." OFF)
option(KILL_15MPC_POWER "Suppresses power below 15 Mpc in 3D." OFF)
option(ASSERT_MESH_IDX "Assert mesh indices lie within boundary" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(gcc_like_cxx "$<COMPILE_LANG_AND_ID:CXX,ARMClang,AppleClang,Clang,GNU,LCC>")
set(intel_like_cxx "$<COMPILE_LANG_AND_ID:CXX,Intel,IntelLLVM>")

# message(${CMAKE_SYSTEM})
# if (APPLE)
#     message(aplle)
# endif()

if (USE_SPHERICAL_DISTANCES)
    add_definitions(-DUSE_SPHERICAL_DIST)
endif()

add_compile_options(-std=c++20)
add_library(MY_OMP_MPI INTERFACE)

if (DEBUG)
    add_compile_options(-g)
    add_definitions(-DDEBUG)
else()
    add_compile_options(
        "$<${gcc_like_cxx}:-O3;-march=native>"
        "$<${intel_like_cxx}:-O3;-xHost>"
    )
endif()

find_package(PkgConfig REQUIRED)
if (ENABLE_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(MY_OMP_MPI INTERFACE OpenMP::OpenMP_CXX)
endif()

find_package(GSL REQUIRED)
# GSL inline definition
add_definitions(-DHAVE_INLINE)
set_property(TARGET GSL::gsl PROPERTY INTERFACE_LINK_LIBRARIES "")

# =======================
# Create a BLAS interface 
# =======================
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BlasInterface.cmake)

# ===
# MPI
# ===
if (ENABLE_MPI)
    add_definitions(-DENABLE_MPI)
    # pkg_search_module(MPI REQUIRED mvapich mpich mpi ompi)
    # set(COMMAND_EXE "mpirun -np 1 ")
    # set(MPI_SKIP_COMPILER_WRAPPER ON)
    find_package(MPI REQUIRED)
    # message(${MPI_VERSION})
    # message("com opt" ${MPI_COMPILE_OPTIONS})
    # message("include dir" ${MPI_INCLUDE_DIRS})
    # message("lib" ${MPI_LIBRARIES})
    # message("flags" ${MPI_CFLAGS})
    # set(MPI_LINKS_MINE mpi)
    target_link_libraries(MY_OMP_MPI INTERFACE MPI::MPI_CXX)
endif()

pkg_check_modules(CFITSIO REQUIRED cfitsio)
add_library(MY_FITSIO_INTERFACE INTERFACE)
target_compile_options(MY_FITSIO_INTERFACE INTERFACE ${CFITSIO_CFLAGS})
target_link_directories(MY_FITSIO_INTERFACE INTERFACE ${CFITSIO_LIBRARY_DIRS})
target_link_libraries(MY_FITSIO_INTERFACE INTERFACE ${CFITSIO_LIBRARIES})

pkg_check_modules(FFTW3 REQUIRED fftw3)
add_library(MY_FFTW3_INTERFACE INTERFACE)
if (ENABLE_OPENMP)
    find_library(FFTW3_DOUBLE_OPENMP_LIB fftw3_omp REQUIRED
        PATHS ${PKG_FFTW3_LIBRARY_DIRS} ${LIB_INSTALL_DIR}
    )
    set(FFTW3_LIBRARIES "fftw3_omp;${FFTW3_LIBRARIES}")
endif()

target_compile_options(MY_FFTW3_INTERFACE INTERFACE ${FFTW3_CFLAGS})
target_link_directories(MY_FFTW3_INTERFACE INTERFACE ${FFTW3_LIBRARY_DIRS})
target_link_libraries(MY_FFTW3_INTERFACE INTERFACE ${FFTW3_LIBRARIES})

# =======================
# Compile options for all
# =======================
include_directories(.)

# ================
# Object libraries
# ================

add_library(GlobalObjLibs OBJECT
    core/global_numbers.cpp io/config_file.cpp io/logger.cpp
    io/io_helper_functions.cpp
)

add_library(CoreObjLibs OBJECT
    mathtools/matrix_helper.cpp
    core/one_qso_estimate.cpp
    core/quadratic_estimate.cpp
    io/qso_file.cpp
    mathtools/real_field.cpp
    core/chunk_estimate.cpp
    mathtools/smoother.cpp
    io/bootstrap_file.cpp
    mathtools/stats.cpp
)
target_link_libraries(CoreObjLibs PUBLIC
    MY_OMP_MPI GSL::gsl MY_BLAS_INTERFACE MY_FITSIO_INTERFACE
    MY_FFTW3_INTERFACE)

add_library(SqTableObjLibs OBJECT
    core/sq_table.cpp io/sq_lookup_table_file.cpp
    core/fiducial_cosmology.cpp mathtools/fourier_integrator.cpp
    mathtools/discrete_interpolation.cpp mathtools/interpolation.cpp
    mathtools/interpolation_2d.cpp mathtools/real_field.cpp
)
target_link_libraries(SqTableObjLibs PUBLIC
    MY_OMP_MPI GSL::gsl MY_BLAS_INTERFACE MY_FITSIO_INTERFACE
    MY_FFTW3_INTERFACE)

add_library(AllObjLibs INTERFACE)
target_sources(AllObjLibs INTERFACE 
    $<TARGET_OBJECTS:GlobalObjLibs> $<TARGET_OBJECTS:CoreObjLibs>
    $<FILTER:$<TARGET_OBJECTS:SqTableObjLibs>,EXCLUDE,/real_field.cpp.o>)

target_link_libraries(AllObjLibs INTERFACE
    MY_OMP_MPI GSL::gsl MY_BLAS_INTERFACE MY_FITSIO_INTERFACE
    MY_FFTW3_INTERFACE)

add_library(Qu3dObjLibs OBJECT
    qu3d/optimal_qu3d.cpp qu3d/cosmology_3d.cpp qu3d/yamamoto_bianchi.cpp
    qu3d/radial_deriv_table.cpp
    mathtools/real_field.cpp mathtools/real_field_3d.cpp
    mathtools/matrix_helper.cpp mathtools/interpolation.cpp
    mathtools/interpolation_2d.cpp mathtools/discrete_interpolation.cpp
    mathtools/stats.cpp mathtools/smoother.cpp mathtools/fftlog.cpp
    mathtools/fourier_integrator.cpp
    mathtools/multipole_interpolation.cpp io/qso_file.cpp)
target_link_libraries(Qu3dObjLibs PUBLIC
    MY_OMP_MPI MY_BLAS_INTERFACE MY_FITSIO_INTERFACE
    MY_FFTW3_INTERFACE GSL::gsl)

if (KILL_15MPC_POWER)
    target_compile_definitions(Qu3dObjLibs PUBLIC KILL_15MPC_POWER)
endif()
if (ASSERT_MESH_IDX)
    target_compile_definitions(Qu3dObjLibs PUBLIC ASSERT_MESH_IDX)
endif()

# custom target to test filtering. Usage: cmake --build . --target print_genex
add_custom_target(print_genex
    COMMAND ${CMAKE_COMMAND} -E echo 'Objects $<FILTER:$<TARGET_OBJECTS:CoreObjLibs>,EXCLUDE,/quadratic_estimate.cpp.o>'
)

# ===========
# Executables
# ===========

add_executable(LyaPowerEstimate programs/LyaPowerEstimate.cpp)
target_link_libraries(LyaPowerEstimate PRIVATE AllObjLibs)

add_executable(LyaPowerxQmlExposure
    programs/LyaPowerxQmlExposure.cpp
    cross/cross_exposure.cpp
    cross/one_qso_exposures.cpp)
target_link_libraries(LyaPowerxQmlExposure PRIVATE AllObjLibs)

add_executable(LyaPower3DEstimate programs/LyaPower3DEstimate.cpp)
target_link_libraries(LyaPower3DEstimate PRIVATE GlobalObjLibs Qu3dObjLibs)

add_executable(CreateSQLookUpTable programs/CreateSQLookUpTable.cpp)
target_link_libraries(CreateSQLookUpTable PRIVATE GlobalObjLibs SqTableObjLibs)

add_executable(lyspeqBootStats programs/lyspeqBootStats.cpp)
#    $<FILTER:$<TARGET_OBJECTS:CoreObjLibs>,EXCLUDE,/quadratic_estimate.cpp.o>)
target_link_libraries(lyspeqBootStats PRIVATE AllObjLibs)

## ---------
## Test exes
## ---------
set_source_files_properties(tests/test_utils.cpp PROPERTIES
    COMPILE_DEFINITIONS "SRCDIR_M=${CMAKE_SOURCE_DIR}"
)
add_executable(cblas_tests
    tests/cblas_tests.cpp tests/test_utils.cpp
    mathtools/matrix_helper.cpp mathtools/real_field.cpp
    mathtools/discrete_interpolation.cpp
)
target_link_libraries(cblas_tests PUBLIC
    OpenMP::OpenMP_CXX GSL::gsl MY_BLAS_INTERFACE MY_FFTW3_INTERFACE)

add_executable(testSQCMatrices tests/testSQCMatrices.cpp tests/test_utils.cpp)
target_link_libraries(testSQCMatrices PRIVATE AllObjLibs)

add_executable(testRedshiftBinning tests/testRedshiftBinning.cpp)
target_link_libraries(testRedshiftBinning PRIVATE AllObjLibs)

add_executable(testRootBrent tests/testRootBrent.cpp)
target_include_directories(testRootBrent PRIVATE ${CMAKE_SOURCE_DIR})

add_executable(testMPIMergeSort tests/testMPIMergeSort.cpp)
target_include_directories(testMPIMergeSort PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(testMPIMergeSort PRIVATE MY_OMP_MPI)

add_executable(testYamamotoBianchi
    tests/test_yamamoto_bianchi.cpp qu3d/yamamoto_bianchi.cpp)
target_include_directories(testYamamotoBianchi PRIVATE ${CMAKE_SOURCE_DIR})

add_executable(testRadialDerivTable
    tests/test_radial_deriv_table.cpp qu3d/radial_deriv_table.cpp)
target_include_directories(testRadialDerivTable PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(testRadialDerivTable PRIVATE OpenMP::OpenMP_CXX GSL::gsl MY_BLAS_INTERFACE)

add_executable(testNeighborSearch tests/test_neighbors.cpp)
target_include_directories(testNeighborSearch PRIVATE ${CMAKE_SOURCE_DIR})

add_executable(testRealField3DInterpolation
    tests/test_real_field_interpolation.cpp tests/test_utils.cpp
    mathtools/real_field_3d.cpp mathtools/real_field.cpp
    mathtools/matrix_helper.cpp mathtools/discrete_interpolation.cpp
)
target_link_libraries(testRealField3DInterpolation PUBLIC
    OpenMP::OpenMP_CXX GSL::gsl MY_BLAS_INTERFACE MY_FFTW3_INTERFACE)

# ===========
# Installation
# ===========
install(TARGETS LyaPowerEstimate LyaPowerxQmlExposure CreateSQLookUpTable lyspeqBootStats LyaPower3DEstimate
        RUNTIME DESTINATION bin)
install(PROGRAMS py/smbivspline.py DESTINATION bin)

# ===========
# Testing
# ===========
add_test(
    NAME clean_test_contents
    COMMAND ${CMAKE_COMMAND} -DTARGET_DIR=${CMAKE_SOURCE_DIR}/tests/output -P "${CMAKE_SOURCE_DIR}/cmake/SetupTestDir.cmake"
)
set_tests_properties(clean_test_contents PROPERTIES FIXTURES_SETUP TestDirFixture)

add_test(NAME TestCBLAS COMMAND cblas_tests)
add_test(NAME TestSqMatrices COMMAND testSQCMatrices tests/input/test.config WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME TestRedshiftBinning COMMAND testRedshiftBinning)
add_test(NAME TestRootBrent COMMAND testRootBrent)
if (ENABLE_MPI)
    foreach(np 1 2 3 5)
        add_test(NAME TestMPIMergeSort_np${np}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:testMPIMergeSort>)
    endforeach()
else()
    add_test(NAME TestMPIMergeSort COMMAND testMPIMergeSort)
endif()
add_test(NAME TestRealField3DInterpolation COMMAND testRealField3DInterpolation)
add_test(NAME TestYamamotoBianchi COMMAND testYamamotoBianchi)
add_test(NAME TestNeighborSearch COMMAND testNeighborSearch)
add_test(NAME TestQmle COMMAND LyaPowerEstimate tests/input/test.config WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME TestxQmle COMMAND LyaPowerxQmlExposure tests/input/test-xqmle.config WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME NumericalAccuracy COMMAND python tests/compareTestResults.py . WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
