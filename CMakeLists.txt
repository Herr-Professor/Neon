cmake_minimum_required(VERSION 3.24)

project(
    Neon
    VERSION 0.1.0
    DESCRIPTION "Minimal nanophotonics simulation suite based on a 2D scalar FDFD Helmholtz solver"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEON_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(NEON_BUILD_TESTS "Build tests" ON)
option(NEON_BUILD_AI_TESTS "Add Python AI smoke tests when a local Neon venv is available" ON)

include(CTest)
include(cmake/Dependencies.cmake)

add_library(
    neon_core
    src/core/Grid2D.cpp
    src/core/Logger.cpp
    src/core/Simulation.cpp
    src/geometry/StructureBuilder.cpp
    src/io/Config.cpp
    src/io/OutputManager.cpp
    src/physics/BoundaryCondition.cpp
    src/physics/MaterialMap.cpp
    src/physics/SourceModel.cpp
    src/post/PostProcessor.cpp
    src/solver/HelmholtzAssembler.cpp
    src/solver/LinearSolver.cpp
    src/validation/Mie.cpp
    src/validation/Validation.cpp
)

target_include_directories(neon_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(neon_core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json)
target_compile_features(neon_core PUBLIC cxx_std_20)

if(NEON_ENABLE_WARNINGS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|AppleClang|GNU")
        target_compile_options(neon_core PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()

add_executable(neon_run src/main.cpp)
target_link_libraries(neon_run PRIVATE neon_core)

if(NEON_BUILD_TESTS AND BUILD_TESTING)
    add_executable(
        neon_tests
        tests/test_boundary.cpp
        tests/test_config.cpp
        tests/test_geometry.cpp
        tests/test_observables.cpp
        tests/test_solver.cpp
        tests/test_validation.cpp
    )
    target_link_libraries(neon_tests PRIVATE neon_core Catch2::Catch2WithMain)
    target_compile_definitions(
        neon_tests
        PRIVATE TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data"
    )
    include(Catch)
    catch_discover_tests(neon_tests)

    if(NEON_BUILD_AI_TESTS)
        set(NEON_PYTHON_TEST_EXECUTABLE "${PROJECT_SOURCE_DIR}/.venv/bin/python")
        if(EXISTS "${NEON_PYTHON_TEST_EXECUTABLE}")
            add_test(
                NAME neon_ai_pipeline_smoke
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_ai_pipeline_smoke.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_ai_pipeline_smoke
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}"
            )
            add_test(
                NAME neon_hybrid_pipeline_smoke
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_hybrid_pipeline_smoke.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_hybrid_pipeline_smoke
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}"
            )
            add_test(
                NAME neon_ensemble_active_pipeline_smoke
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_ensemble_active_learning_smoke.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_ensemble_active_pipeline_smoke
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}"
            )
            add_test(
                NAME neon_validation_workflows_smoke
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_validation_workflows_smoke.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_validation_workflows_smoke
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}"
            )
            add_test(
                NAME neon_mie_reference
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/mie_reference.py"
            )
            add_test(
                NAME neon_study_pipeline
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_study_pipeline.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_study_pipeline
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR};MPLCONFIGDIR=${PROJECT_BINARY_DIR}/mplconfig"
            )
            add_test(
                NAME neon_neonbench_artifacts
                COMMAND
                    "${NEON_PYTHON_TEST_EXECUTABLE}"
                    "${PROJECT_SOURCE_DIR}/tests/python/test_neonbench.py"
                    "${PROJECT_SOURCE_DIR}"
                    "${PROJECT_BINARY_DIR}"
            )
            set_tests_properties(
                neon_neonbench_artifacts
                PROPERTIES
                    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}"
                    LABELS "qualification"
            )
        else()
            message(STATUS "Skipping Neon AI smoke tests because ${NEON_PYTHON_TEST_EXECUTABLE} is not available.")
        endif()
    endif()
endif()
