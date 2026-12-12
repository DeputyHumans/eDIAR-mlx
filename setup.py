"""Build the in-process Swift runtime into a platform wheel."""
import os
import platform
from pathlib import Path
import shutil
import subprocess

from setuptools import setup, Distribution
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel

ROOT = Path(__file__).resolve().parent


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BuildNative(build_py):
    def run(self):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("ediar-mlx requires Apple Silicon and macOS 15 or newer.")
        subprocess.run(["sh", str(ROOT / "tools/build_native.sh")], cwd=ROOT, check=True)
        super().run()
        products = ROOT / "build/DerivedData/Build/Products/Release"
        target = Path(self.build_lib) / "ediar_mlx/lib"
        # Dependency checkout licenses may be read-only; recreate staged resources
        # so a second build does not try to overwrite a read-only copied license.
        if target.exists(): shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        library = target / "libEDiarizationC.dylib"
        shutil.copy2(products / "PackageFrameworks/EDiarizationC.framework/EDiarizationC", library)
        subprocess.run(["install_name_tool", "-id", "@rpath/libEDiarizationC.dylib", str(library)], check=True)
        subprocess.run(["codesign", "--force", "--sign", "-", str(library)], check=True)
        shutil.copy2(products / "mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib", target)
        for package, license in [("mlx-swift", "LICENSE"), ("swift-numerics", "LICENSE.txt")]:
            shutil.copy2(ROOT / "build/DerivedData/SourcePackages/checkouts" / package / license, target / (package + ".LICENSE"))
        shutil.copy2(ROOT / "build/DerivedData/SourcePackages/checkouts/mlx-swift/Source/Cmlx/mlx/LICENSE", target / "mlx.LICENSE")
        shutil.copy2(ROOT / "LICENSES/e-means-MIT.txt", target)
        shutil.copy2(ROOT / "NOTICE", target)


class NativeWheel(bdist_wheel):
    def get_tag(self):
        # ctypes bridge has a stable C ABI, independent of the Python minor version.
        return "py3", "none", "macosx_15_0_arm64"


setup(distclass=NativeDistribution, cmdclass={"build_py": BuildNative, "bdist_wheel": NativeWheel})
