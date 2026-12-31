#!/usr/bin/env python3
# Copyright (c)  2023  Xiaomi Corporation

import glob
import os
import re
from pathlib import Path

import jinja2

SHERPA_ONNX_DIR = Path(__file__).resolve().parent.parent.parent

src_dir = os.environ.get("src_dir", "/tmp")


def get_version():
    cmake_file = SHERPA_ONNX_DIR / "CMakeLists.txt"
    with open(cmake_file) as f:
        content = f.read()

    version = re.search(r"set\(SHERPA_ONNX_VERSION (.*)\)", content).group(1)
    return version.strip('"')


def read_proj_file(filename):
    with open(filename) as f:
        return f.read()


def get_dict():
    return {
        "version": get_version(),
    }


def get_rids():
    all_rids = [
        "linux-x64", "linux-arm64", "android-arm64", "android-x64",
        "osx-x64", "osx-arm64", "win-x64", "win-x86", "win-arm64",
    ]
    selected = os.environ.get("DOTNET_RIDS")
    if not selected:
        return all_rids
    rids = [rid.strip() for rid in selected.split(",") if rid.strip()]
    unknown = sorted(set(rids) - set(all_rids))
    if unknown:
        raise ValueError(f"Unknown .NET runtime IDs: {unknown}")
    return rids


def process_android(s, rid):
    libs = [
        "libonnxruntime.so",
        "libsherpa-onnx-c-api.so",
    ]
    prefix = f"{src_dir}/android-{rid}/"
    libs = [prefix + lib for lib in libs]
    libs = "\n      ;".join(libs)

    d = get_dict()
    d["dotnet_rid"] = f"android-{rid}"
    d["libs"] = libs

    environment = jinja2.Environment()
    template = environment.from_string(s)
    s = template.render(**d)
    with open(f"./android-{rid}/sherpa-onnx.runtime.csproj", "w") as f:
        f.write(s)


def process_linux(s, rid):
    libs = [
        "libonnxruntime.so",
        "libsherpa-onnx-c-api.so",
    ]
    prefix = f"{src_dir}/linux-{rid}/"
    libs = [prefix + lib for lib in libs]
    libs = "\n      ;".join(libs)

    d = get_dict()
    d["dotnet_rid"] = f"linux-{rid}"
    d["libs"] = libs

    environment = jinja2.Environment()
    template = environment.from_string(s)
    s = template.render(**d)
    with open(f"./linux-{rid}/sherpa-onnx.runtime.csproj", "w") as f:
        f.write(s)


def process_macos(s, rid):
    lib_dir = os.path.join(src_dir, f"macos-{rid}")
    onnx_libs = glob.glob(os.path.join(lib_dir, "libonnxruntime.dylib"))
    if not onnx_libs:
        raise FileNotFoundError(f"No libonnxruntime.dylib found in {lib_dir}")

    other_libs = [os.path.join(lib_dir, "libsherpa-onnx-c-api.dylib")]
    libs = onnx_libs + other_libs
    libs_str = "\n      ;".join(libs)

    d = get_dict()
    d["dotnet_rid"] = f"osx-{rid}"
    d["libs"] = libs_str

    environment = jinja2.Environment()
    template = environment.from_string(s)
    s = template.render(**d)
    with open(f"./macos-{rid}/sherpa-onnx.runtime.csproj", "w") as f:
        f.write(s)


def process_windows(s, rid):
    libs = [
        "onnxruntime.dll",
        "sherpa-onnx-c-api.dll",
    ]

    prefix = f"{src_dir}/windows-{rid}/"
    libs = [prefix + lib for lib in libs]
    libs = "\n      ;".join(libs)

    d = get_dict()
    d["dotnet_rid"] = f"win-{rid}"
    d["libs"] = libs

    environment = jinja2.Environment()
    template = environment.from_string(s)
    s = template.render(**d)
    with open(f"./windows-{rid}/sherpa-onnx.runtime.csproj", "w") as f:
        f.write(s)


def main():
    s = read_proj_file("./sherpa-onnx.csproj.runtime.in")
    for rid in get_rids():
        family, arch = rid.split("-", 1)
        if family == "linux":
            process_linux(s, arch)
        elif family == "osx":
            process_macos(s, arch)
        elif family == "win":
            process_windows(s, arch)
        elif family == "android":
            process_android(s, arch)

    s = read_proj_file("./sherpa-onnx.csproj.in")
    d = get_dict()
    d["packages_dir"] = str(SHERPA_ONNX_DIR / "scripts/dotnet/packages")
    rids = get_rids()
    d["runtime_identifiers"] = ";".join(rids)
    d["runtime_package_references"] = "\n".join(
        f'    <PackageReference Include="org.k2fsa.sherpa.onnx.runtime.{rid}" '
        f'Version="{d["version"]}" />'
        for rid in rids
    )

    environment = jinja2.Environment()
    template = environment.from_string(s)
    s = template.render(**d)
    with open("./all/sherpa-onnx.csproj", "w") as f:
        f.write(s)


if __name__ == "__main__":
    main()
