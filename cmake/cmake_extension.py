# cmake/cmake_extension.py
# Copyright (c)  2023  Xiaomi Corporation
#
# flake8: noqa

import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import glob
import setuptools
from setuptools.command.build_ext import build_ext


def need_split_package():
    ans = os.environ.get("SHERPA_ONNX_SPLIT_PYTHON_PACKAGE", None)
    return ans is not None


def is_for_pypi():
    ans = os.environ.get("SHERPA_ONNX_IS_FOR_PYPI", None)
    return ans is not None


def is_macos():
    return platform.system() == "Darwin"


def is_windows():
    return platform.system() == "Windows"


def is_linux():
    return platform.system() == "Linux"


def is_arm64():
    return platform.machine() in ["arm64", "aarch64"]


def is_arm32():
    # armv8l is a 32-bit armv7 userland running on an aarch64 kernel
    return platform.machine() in ["arm", "armv7l", "armv8l"]


def is_x86():
    return platform.machine() in ["i386", "i686", "x86_64"]


def enable_alsa():
    build_alsa = os.environ.get("SHERPA_ONNX_ENABLE_ALSA", None)
    return build_alsa and is_linux() and (is_arm64() or is_arm32() or is_x86())


def get_binaries():
    binaries = [
        "sherpa-onnx",
        "sherpa-onnx-fa",
        "sherpa-onnx-keyword-spotter",
        "sherpa-onnx-keyword-spotter-microphone",
        "sherpa-onnx-microphone",
        "sherpa-onnx-microphone-offline",
        "sherpa-onnx-microphone-offline-audio-tagging",
        "sherpa-onnx-microphone-offline-speaker-identification",
        "sherpa-onnx-offline",
        "sherpa-onnx-offline-audio-tagging",
        "sherpa-onnx-offline-denoiser",
        "sherpa-onnx-offline-diacritization",
        "sherpa-onnx-offline-language-identification",
        "sherpa-onnx-offline-machine-translation",
        "sherpa-onnx-offline-parallel",
        "sherpa-onnx-offline-punctuation",
        "sherpa-onnx-offline-source-separation",
        "sherpa-onnx-offline-speaker-diarization",
        "sherpa-onnx-offline-tts",
        "sherpa-onnx-offline-tts-play",
        "sherpa-onnx-offline-websocket-server",
        "sherpa-onnx-online-denoiser",
        "sherpa-onnx-online-punctuation",
        "sherpa-onnx-online-websocket-client",
        "sherpa-onnx-online-websocket-server",
        "sherpa-onnx-vad",
        "sherpa-onnx-vad-microphone",
        "sherpa-onnx-vad-microphone-offline-asr",
        "sherpa-onnx-vad-microphone-simulated-streaming-asr",
        "sherpa-onnx-vad-with-offline-asr",
        "sherpa-onnx-vad-with-online-asr",
        "sherpa-onnx-version",
        "sherpa-onnx-pa-devs",
    ]

    if enable_alsa():
        binaries += [
            "sherpa-onnx-keyword-spotter-alsa",
            "sherpa-onnx-alsa",
            "sherpa-onnx-alsa-offline",
            "sherpa-onnx-alsa-offline-audio-tagging",
            "sherpa-onnx-alsa-offline-speaker-identification",
            "sherpa-onnx-offline-tts-play-alsa",
            "sherpa-onnx-vad-alsa",
            "sherpa-onnx-vad-alsa-offline-asr",
        ]

    if is_windows():
        binaries += [
            "onnxruntime.dll",
            "sherpa-onnx-c-api.dll",
            "sherpa-onnx-cxx-api.dll",
        ]

    return binaries


try:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

    class bdist_wheel(_bdist_wheel):
        def finalize_options(self):
            _bdist_wheel.finalize_options(self)
            # In this case, the generated wheel has a name in the form
            # sherpa-xxx-pyxx-none-any.whl
            if is_for_pypi() and not is_macos():
                self.root_is_pure = True
            else:
                # The generated wheel has a name ending with
                # -linux_x86_64.whl
                self.root_is_pure = False

except ImportError:
    bdist_wheel = None


def cmake_extension(name, *args, **kwargs) -> setuptools.Extension:
    kwargs["language"] = "c++"
    sources = []
    return setuptools.Extension(name, sources, *args, **kwargs)


class BuildExtension(build_ext):
    def build_extension(self, ext: setuptools.extension.Extension):
        # build/temp.linux-x86_64-3.8
        os.makedirs(self.build_temp, exist_ok=True)

        # build/lib.linux-x86_64-3.8
        os.makedirs(self.build_lib, exist_ok=True)

        out_bin_dir = Path(self.build_lib).resolve().parent / "sherpa_onnx" / "bin"
        install_dir = Path(self.build_lib).resolve() / "sherpa_onnx"

        sherpa_onnx_dir = Path(__file__).parent.parent.resolve()

        cmake_args = os.environ.get("SHERPA_ONNX_CMAKE_ARGS", "")
        make_args = os.environ.get("SHERPA_ONNX_MAKE_ARGS", "")
        system_make_args = os.environ.get("MAKEFLAGS", "")

        if cmake_args == "":
            cmake_args = "-DCMAKE_BUILD_TYPE=Release"

        extra_cmake_args = ""
        if not need_split_package():
            extra_cmake_args += f" -DCMAKE_INSTALL_PREFIX={install_dir} "
        extra_cmake_args += " -DBUILD_SHARED_LIBS=ON "

        if not need_split_package():
            extra_cmake_args += " -DSHERPA_ONNX_ENABLE_C_API=ON "

        extra_cmake_args += " -DSHERPA_ONNX_BUILD_C_API_EXAMPLES=OFF "
        extra_cmake_args += " -DSHERPA_ONNX_ENABLE_CHECK=OFF "
        extra_cmake_args += " -DSHERPA_ONNX_ENABLE_PYTHON=ON "
        extra_cmake_args += " -DSHERPA_ONNX_ENABLE_PORTAUDIO=ON "
        if not need_split_package():
            extra_cmake_args += " -DSHERPA_ONNX_ENABLE_WEBSOCKET=ON "

        if "PYTHON_EXECUTABLE" not in cmake_args:
            print(f"Setting PYTHON_EXECUTABLE to {sys.executable}")
            cmake_args += f" -DPYTHON_EXECUTABLE={sys.executable}"

        # putting `cmake_args` from env variable ${SHERPA_ONNX_CMAKE_ARGS} last,
        # so they can onverride the "defaults" stored in `extra_cmake_args`
        cmake_args = extra_cmake_args + cmake_args

        if is_windows():
            if not need_split_package():
                build_cmd = f"""
             cmake {cmake_args} -B {self.build_temp} -S {sherpa_onnx_dir}
             cmake --build {self.build_temp} --target install --config Release -- -m:2
                """
            else:
                build_cmd = f"""
             cmake {cmake_args} -B {self.build_temp} -S {sherpa_onnx_dir}
             cmake --build {self.build_temp} --target _sherpa_onnx --config Release -- -m:2
                """

            print(f"build command is:\n{build_cmd}")

            cmake_configure_cmd = (
                f'cmake {cmake_args} -B "{self.build_temp}" -S "{sherpa_onnx_dir}"'
            )
            print("cmake_configure_cmd", cmake_configure_cmd)

            ret = subprocess.run(cmake_configure_cmd, shell=True).returncode

            if ret != 0:
                raise Exception("Failed to configure sherpa-onnx")

            if not need_split_package():
                cmake_build_cmd = [
                    "cmake",
                    "--build",
                    str(self.build_temp),
                    "--target",
                    "install",
                    "--config",
                    "Release",
                    "--",
                    "-m:2",
                ]
                print("cmake_build_cmd", cmake_build_cmd)
                ret = subprocess.run(cmake_build_cmd, shell=False).returncode
            else:
                cmake_build_cmd = [
                    "cmake",
                    "--build",
                    str(self.build_temp),
                    "--target",
                    "_sherpa_onnx",
                    "--config",
                    "Release",
                    "--",
                    "-m:2",
                ]
                print("cmake_build_cmd", cmake_build_cmd)
                ret = subprocess.run(cmake_build_cmd, shell=False).returncode

            if ret != 0:
                raise Exception("Failed to build and install sherpa")
        else:
            if make_args == "" and system_make_args == "":
                print("for fast compilation, run:")
                print('export SHERPA_ONNX_MAKE_ARGS="-j"; python setup.py install')
                print('Setting make_args to "-j4"')
                make_args = "-j4"

            if "-G Ninja" in cmake_args:
                if not need_split_package():
                    build_cmd = f"""
                        cd {self.build_temp}
                        cmake {cmake_args} {sherpa_onnx_dir}
                        ninja {make_args} install
                    """
                else:
                    build_cmd = f"""
                        cd {self.build_temp}
                        cmake {cmake_args} {sherpa_onnx_dir}
                        ninja {make_args} _sherpa_onnx
                    """
            else:
                if not need_split_package():
                    build_cmd = f"""
                        cd {self.build_temp}

                        cmake {cmake_args} {sherpa_onnx_dir}

                        make {make_args} install/strip
                    """
                else:
                    build_cmd = f"""
                        cd {self.build_temp}

                        cmake {cmake_args} {sherpa_onnx_dir}

                        make {make_args} _sherpa_onnx
                    """
            print(f"build command is:\n{build_cmd}")

            # Parse cmake_args and make_args into lists for safer execution
            # Use shlex.split() for safer parsing of user-provided arguments
            cmake_args_list = shlex.split(cmake_args)
            make_args_list = shlex.split(make_args) if make_args else []

            # Change to build_temp directory and execute commands
            original_dir = os.getcwd()
            try:
                os.chdir(self.build_temp)

                # Run cmake configuration
                cmake_cmd = ["cmake"] + cmake_args_list + [str(sherpa_onnx_dir)]
                ret = subprocess.run(cmake_cmd, shell=False).returncode
                if ret != 0:
                    raise Exception("Failed to configure sherpa")

                # Run build command
                if "-G Ninja" in cmake_args:
                    if not need_split_package():
                        build_cmd_list = ["ninja"] + make_args_list + ["install"]
                    else:
                        build_cmd_list = ["ninja"] + make_args_list + ["_sherpa_onnx"]
                else:
                    if not need_split_package():
                        build_cmd_list = ["make"] + make_args_list + ["install/strip"]
                    else:
                        build_cmd_list = ["make"] + make_args_list + ["_sherpa_onnx"]

                ret = subprocess.run(build_cmd_list, shell=False).returncode
            finally:
                os.chdir(original_dir)

            if ret != 0:
                raise Exception(
                    "\nBuild sherpa-onnx failed. Please check the error message.\n"
                    "You can ask for help by creating an issue on GitHub.\n"
                    "\nClick:\n\thttps://github.com/k2-fsa/sherpa-onnx/issues/new\n"  # noqa
                )

        if need_split_package():
            dst = os.path.join(f"{self.build_lib}", "sherpa_onnx", "lib")
            os.makedirs(dst, exist_ok=True)
            # Directory listing for debugging - safe with shell=False
            if is_windows():
                # On Windows, use PowerShell's Get-ChildItem or just skip the listing
                # since 'dir' is a shell built-in. For safety, we'll just skip it.
                pass
            else:
                subprocess.run(["ls", "-la", dst], shell=False)

            ext = "pyd" if sys.platform.startswith("win") else "so"
            pattern = os.path.join(self.build_temp, "**", f"_sherpa_onnx.*.{ext}")
            matches = glob.glob(pattern, recursive=True)
            print("matches", list(matches))

            for f in matches:
                print(f, os.path.join(f"{self.build_lib}", "sherpa_onnx", "lib"))
                shutil.copy(f"{f}", dst)
                # Directory listing for debugging - safe with shell=False
                if is_windows():
                    # On Windows, use PowerShell's Get-ChildItem or just skip the listing
                    # since 'dir' is a shell built-in. For safety, we'll just skip it.
                    pass
                else:
                    subprocess.run(["ls", "-la", dst], shell=False)

            return

        suffix = ".exe" if is_windows() else ""
        # Remember to also change setup.py

        binaries = get_binaries()

        # setup.py creates this directory only when it also installs binaries,
        # i.e., not when SHERPA_ONNX_ENABLE_BINARY=OFF. The DLLs below are
        # copied regardless, so make sure the destination exists.
        os.makedirs(out_bin_dir, exist_ok=True)

        for f in binaries:
            suffix = "" if ".dll" in f else suffix
            src_file = install_dir / "bin" / (f + suffix)
            if not src_file.is_file():
                src_file = install_dir / "lib" / (f + suffix)
            if not src_file.is_file():
                src_file = install_dir / ".." / (f + suffix)

            if not src_file.is_file():
                continue

            print(f"Copying {src_file} to {out_bin_dir}/")
            shutil.copy(f"{src_file}", f"{out_bin_dir}")

        if Path(f"{install_dir}/bin").is_dir():
            shutil.rmtree(f"{install_dir}/bin")
        if Path(f"{install_dir}/share").is_dir():
            shutil.rmtree(f"{install_dir}/share")
        if Path(f"{install_dir}/lib/pkgconfig").is_dir():
            shutil.rmtree(f"{install_dir}/lib/pkgconfig")
