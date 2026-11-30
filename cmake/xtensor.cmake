

if(PIXELPIPES_FETCH_DEPENDENCIES)
    ExternalProject_Add(xtl
        PREFIX "${PIXELPIPES_EXTERNAL_PROJECT_ROOT}/xtl"
        GIT_REPOSITORY ${PIXELPIPES_XTL_REPOSITORY}
        GIT_TAG ${PIXELPIPES_XTL_REVISION}
        TEST_COMMAND ""
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${CMAKE_EXTERNALS_DIR}xtensor/
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    )
    ExternalProject_Add(xsimd
        PREFIX "${PIXELPIPES_EXTERNAL_PROJECT_ROOT}/xsimd"
        GIT_REPOSITORY ${PIXELPIPES_XSIMD_REPOSITORY}
        GIT_TAG ${PIXELPIPES_XSIMD_REVISION}
        TEST_COMMAND ""
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${CMAKE_EXTERNALS_DIR}xtensor/
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    )
    ExternalProject_Add(xtensor
        PREFIX "${PIXELPIPES_EXTERNAL_PROJECT_ROOT}/xtensor"
        GIT_REPOSITORY ${PIXELPIPES_XTENSOR_REPOSITORY}
        GIT_TAG ${PIXELPIPES_XTENSOR_REVISION}
        TEST_COMMAND ""
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${CMAKE_EXTERNALS_DIR}xtensor/
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    )
    ADD_DEPENDENCIES(xtensor xtl xsimd)
    SET(XTENSOR_TARGET xtl xsimd xtensor)
    SET(XTENSOR_INCLUDE_DIRS "${CMAKE_EXTERNALS_DIR}xtensor/include/")
else()
    # The dependency-preparation stage installs all three header-only
    # projects below the shared prefix. Keep the lookup anchored there so an
    # unrelated system installation cannot be selected by the wheel build.
    set(_PIXELPIPES_XTENSOR_INCLUDE_DIR
        "${CMAKE_EXTERNALS_DIR}xtensor/include")
    find_path(XTENSOR_INCLUDE_DIR NAMES xtensor/xarray.hpp
        HINTS "${_PIXELPIPES_XTENSOR_INCLUDE_DIR}")
    find_path(XTL_INCLUDE_DIR NAMES xtl/xsequence.hpp
        HINTS "${_PIXELPIPES_XTENSOR_INCLUDE_DIR}")
    find_path(XSIMD_INCLUDE_DIR NAMES xsimd/xsimd.hpp
        HINTS "${_PIXELPIPES_XTENSOR_INCLUDE_DIR}")
    if(NOT XTENSOR_INCLUDE_DIR OR NOT XTL_INCLUDE_DIR OR NOT XSIMD_INCLUDE_DIR)
        message(FATAL_ERROR "No-network mode requires installed xtensor, xtl and xsimd headers (set CMAKE_PREFIX_PATH or the *_INCLUDE_DIR cache variables)")
    endif()
    SET(XTENSOR_TARGET "")
    SET(XTENSOR_INCLUDE_DIRS "${XTENSOR_INCLUDE_DIR};${XTL_INCLUDE_DIR};${XSIMD_INCLUDE_DIR}")
endif()
