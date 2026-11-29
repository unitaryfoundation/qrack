# Compiler and linker hardening.
#
# Applied PRIVATE to every compiled target declared in this directory (the
# library, the P/Invoke shared library, tests, benchmarks, examples, and
# qrack_cl_precompile). FetchContent dependencies live in subdirectories and
# are left alone. Each flag is probed first, so unsupported toolchains just
# skip it. Flags are restricted to C/C++ translation units, so nvcc and HIP
# device compilation are not affected.

option (ENABLE_HARDENING "Enable compiler and linker hardening flags" ON)
option (ENABLE_STDLIB_ASSERTIONS "Enable libstdc++/libc++ bounds assertions (has a runtime cost)" OFF)

if (EMSCRIPTEN OR ENABLE_EMIT_LLVM)
    set (ENABLE_HARDENING OFF)
endif (EMSCRIPTEN OR ENABLE_EMIT_LLVM)

if (ENABLE_HARDENING)
    message ("Build hardening is: ON")
else (ENABLE_HARDENING)
    message ("Build hardening is: OFF")
endif (ENABLE_HARDENING)

if (ENABLE_HARDENING)
    include (CheckCXXCompilerFlag)
    include (CheckCXXSourceCompiles)

    set (QRACK_HARDENING_COMPILE_OPTS "")
    set (QRACK_HARDENING_LINK_FLAGS "")
    set (QRACK_HARDENING_EXE_LINK_FLAGS "")

    # Probe a compile flag; append it to QRACK_HARDENING_COMPILE_OPTS if accepted.
    macro (qrack_harden_cxx_flag FLAG VAR)
        check_cxx_compiler_flag ("${FLAG}" ${VAR})
        if (${VAR})
            list (APPEND QRACK_HARDENING_COMPILE_OPTS "${FLAG}")
        endif (${VAR})
    endmacro (qrack_harden_cxx_flag)

    # Probe a linker flag by linking a trivial program (works on CMake 3.10,
    # where check_linker_flag and CMAKE_REQUIRED_LINK_OPTIONS do not exist).
    macro (qrack_harden_link_flag FLAG VAR OUTLIST)
        set (_qrack_saved_required_flags "${CMAKE_REQUIRED_FLAGS}")
        set (CMAKE_REQUIRED_FLAGS "${FLAG}")
        check_cxx_source_compiles ("int main() { return 0; }" ${VAR})
        set (CMAKE_REQUIRED_FLAGS "${_qrack_saved_required_flags}")
        if (${VAR})
            set (${OUTLIST} "${${OUTLIST}} ${FLAG}")
        endif (${VAR})
    endmacro (qrack_harden_link_flag)

    if (MSVC)
        # /GS is on by default; state it so that it survives flag overrides.
        list (APPEND QRACK_HARDENING_COMPILE_OPTS /GS /guard:cf)
        set (QRACK_HARDENING_LINK_FLAGS "/guard:cf /DYNAMICBASE /NXCOMPAT")
        if ((MSVC_VERSION GREATER_EQUAL 1920) AND (CMAKE_SIZEOF_VOID_P EQUAL 8) AND
            (CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|X86|x86"))
            set (QRACK_HARDENING_LINK_FLAGS "${QRACK_HARDENING_LINK_FLAGS} /CETCOMPAT")
        endif ()
    else (MSVC)
        # Buffer-overflow checks in libc calls. The distro default may already
        # define _FORTIFY_SOURCE, so undefine it first; with -Wall -Werror a
        # redefinition would break the build. Level 3 needs
        # __builtin_dynamic_object_size (GCC >= 12, Clang >= 9).
        check_cxx_source_compiles ("
            #if !defined(__has_builtin)
            #error no __has_builtin
            #elif !__has_builtin(__builtin_dynamic_object_size)
            #error no __builtin_dynamic_object_size
            #endif
            int main() { return 0; }" QRACK_HAS_DYNAMIC_OBJECT_SIZE)
        if (QRACK_HAS_DYNAMIC_OBJECT_SIZE)
            list (APPEND QRACK_HARDENING_COMPILE_OPTS -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3)
        else (QRACK_HAS_DYNAMIC_OBJECT_SIZE)
            list (APPEND QRACK_HARDENING_COMPILE_OPTS -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)
        endif (QRACK_HAS_DYNAMIC_OBJECT_SIZE)

        qrack_harden_cxx_flag (-fstack-protector-strong QRACK_HAS_STACK_PROTECTOR_STRONG)
        if (NOT APPLE)
            qrack_harden_cxx_flag (-fstack-clash-protection QRACK_HAS_STACK_CLASH_PROTECTION)
        endif (NOT APPLE)
        
        if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86|x86)$")
            qrack_harden_cxx_flag (-fcf-protection=full QRACK_HAS_CF_PROTECTION)
        elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND NOT APPLE)
            qrack_harden_cxx_flag (-mbranch-protection=standard QRACK_HAS_BRANCH_PROTECTION)
        endif ()
        qrack_harden_cxx_flag (-Wformat QRACK_HAS_WFORMAT)
        if (QRACK_HAS_WFORMAT)
            qrack_harden_cxx_flag (-Werror=format-security QRACK_HAS_WERROR_FORMAT_SECURITY)
        endif (QRACK_HAS_WFORMAT)

        if (ENABLE_STDLIB_ASSERTIONS)
            list (APPEND QRACK_HARDENING_COMPILE_OPTS
                -D_GLIBCXX_ASSERTIONS
                -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
        endif (ENABLE_STDLIB_ASSERTIONS)

        if (NOT APPLE)
            # ELF only: full RELRO, eager binding, non-executable stack.
            qrack_harden_link_flag ("-Wl,-z,relro" QRACK_HAS_LD_RELRO QRACK_HARDENING_LINK_FLAGS)
            qrack_harden_link_flag ("-Wl,-z,now" QRACK_HAS_LD_NOW QRACK_HARDENING_LINK_FLAGS)
            qrack_harden_link_flag ("-Wl,-z,noexecstack" QRACK_HAS_LD_NOEXECSTACK QRACK_HARDENING_LINK_FLAGS)
            # Position-independent executables (CMake 3.10 has no CheckPIESupported).
            qrack_harden_link_flag ("-fPIE -pie" QRACK_HAS_PIE QRACK_HARDENING_EXE_LINK_FLAGS)
        endif (NOT APPLE)
    endif (MSVC)

    message ("Hardening compile options: ${QRACK_HARDENING_COMPILE_OPTS}")
    message ("Hardening link flags:${QRACK_HARDENING_LINK_FLAGS}")
    if (QRACK_HARDENING_EXE_LINK_FLAGS)
        message ("Hardening executable link flags:${QRACK_HARDENING_EXE_LINK_FLAGS}")
    endif (QRACK_HARDENING_EXE_LINK_FLAGS)

    function (qrack_harden_target TGT)
        get_target_property (_type ${TGT} TYPE)
        if (NOT _type MATCHES "^(STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY|EXECUTABLE)$")
            return ()
        endif ()
        target_compile_options (${TGT} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:${QRACK_HARDENING_COMPILE_OPTS}>"
            "$<$<COMPILE_LANGUAGE:C>:${QRACK_HARDENING_COMPILE_OPTS}>")
        # Static archives and object libraries are not linked; their objects
        # pick up the link flags of whatever consumes them.
        if (_type MATCHES "^(SHARED_LIBRARY|MODULE_LIBRARY|EXECUTABLE)$")
            set (_flags "${QRACK_HARDENING_LINK_FLAGS}")
            if (_type STREQUAL "EXECUTABLE")
                set_property (TARGET ${TGT} PROPERTY POSITION_INDEPENDENT_CODE ON)
                set (_flags "${_flags}${QRACK_HARDENING_EXE_LINK_FLAGS}")
            endif ()
            if (_flags)
                set_property (TARGET ${TGT} APPEND_STRING PROPERTY LINK_FLAGS " ${_flags}")
            endif (_flags)
        endif ()
    endfunction (qrack_harden_target)

    get_property (_qrack_targets DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach (_tgt ${_qrack_targets})
        qrack_harden_target (${_tgt})
    endforeach (_tgt)
endif (ENABLE_HARDENING)
