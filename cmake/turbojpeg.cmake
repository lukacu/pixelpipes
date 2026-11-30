set(PIXELPIPES_TURBOJPEG_SOURCE_DIR "" CACHE PATH
    "Source directory for the libjpeg-turbo build")

set(_PIXELPIPES_TURBOJPEG_PREFIX "${CMAKE_EXTERNALS_DIR}turbojpeg")
if(MSVC)
    set(_PIXELPIPES_TURBOJPEG_LIBRARY_NAME "turbojpeg-static${CMAKE_STATIC_LIBRARY_SUFFIX}")
else()
    set(_PIXELPIPES_TURBOJPEG_LIBRARY_NAME
        "${CMAKE_STATIC_LIBRARY_PREFIX}turbojpeg${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
set(_PIXELPIPES_TURBOJPEG_LIBRARY
    "${_PIXELPIPES_TURBOJPEG_PREFIX}/lib/${_PIXELPIPES_TURBOJPEG_LIBRARY_NAME}")
set(_PIXELPIPES_TURBOJPEG_INCLUDE_DIR "${_PIXELPIPES_TURBOJPEG_PREFIX}/include")
file(MAKE_DIRECTORY "${_PIXELPIPES_TURBOJPEG_INCLUDE_DIR}")

set(_PIXELPIPES_TURBOJPEG_CMAKE_ARGS
    -DCMAKE_INSTALL_PREFIX=${_PIXELPIPES_TURBOJPEG_PREFIX}
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    -DCMAKE_INSTALL_LIBDIR=lib
    -DENABLE_SHARED=OFF
    -DENABLE_STATIC=ON
    -DWITH_TURBOJPEG=ON
)

if(PIXELPIPES_FETCH_DEPENDENCIES)
    if(NOT EXISTS "${_PIXELPIPES_TURBOJPEG_LIBRARY}")
        ExternalProject_Add(turbojpeg
            PREFIX "${PIXELPIPES_EXTERNAL_PROJECT_ROOT}/turbojpeg"
            GIT_REPOSITORY ${PIXELPIPES_TURBOJPEG_REPOSITORY}
            GIT_TAG ${PIXELPIPES_TURBOJPEG_REVISION}
            CMAKE_ARGS ${_PIXELPIPES_TURBOJPEG_CMAKE_ARGS}
            BUILD_BYPRODUCTS "${_PIXELPIPES_TURBOJPEG_LIBRARY}"
            TEST_COMMAND ""
        )
    else()
        add_custom_target(turbojpeg)
    endif()
elseif(EXISTS "${_PIXELPIPES_TURBOJPEG_LIBRARY}" AND
       EXISTS "${_PIXELPIPES_TURBOJPEG_INCLUDE_DIR}/turbojpeg.h")
    # The dependency-preparation step already built and installed the static
    # library. Reuse it in no-network mode instead of requiring its source
    # checkout to be carried into every wheel build environment.
    add_custom_target(turbojpeg)
elseif(PIXELPIPES_TURBOJPEG_SOURCE_DIR AND
       EXISTS "${PIXELPIPES_TURBOJPEG_SOURCE_DIR}/CMakeLists.txt")
    # Keep source-tree builds available for offline development environments
    # that do not have a prepared turbojpeg installation.
    ExternalProject_Add(turbojpeg
        SOURCE_DIR "${PIXELPIPES_TURBOJPEG_SOURCE_DIR}"
        BINARY_DIR "${PIXELPIPES_EXTERNAL_PROJECT_ROOT}/turbojpeg-build"
        CMAKE_ARGS ${_PIXELPIPES_TURBOJPEG_CMAKE_ARGS}
        BUILD_BYPRODUCTS "${_PIXELPIPES_TURBOJPEG_LIBRARY}"
        UPDATE_COMMAND ""
        TEST_COMMAND ""
    )
else()
    message(FATAL_ERROR
        "No-network mode requires an installed libjpeg-turbo static "
        "library and headers, or a source directory via "
        "PIXELPIPES_TURBOJPEG_SOURCE_DIR.")
endif()

add_library(pixelpipes_turbojpeg STATIC IMPORTED)
set_target_properties(pixelpipes_turbojpeg PROPERTIES
    IMPORTED_LOCATION "${_PIXELPIPES_TURBOJPEG_LIBRARY}"
    IMPORTED_LINK_INTERFACE_LANGUAGES "C"
    INTERFACE_INCLUDE_DIRECTORIES "${_PIXELPIPES_TURBOJPEG_INCLUDE_DIR}"
)
add_dependencies(pixelpipes_turbojpeg turbojpeg)

if(UNIX)
    set_property(TARGET pixelpipes_turbojpeg APPEND PROPERTY
        INTERFACE_LINK_LIBRARIES "m;${CMAKE_DL_LIBS};Threads::Threads")
endif()
