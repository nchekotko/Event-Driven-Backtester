#!/usr/bin/env python3
"""
Build native extensions for the event-driven backtester.

This script builds both Rust and C++ extensions:
- Rust: Uses maturin for PyO3-based extensions
- C++: Uses CMake and pybind11

Usage:
    python scripts/build_native.py          # Build all
    python scripts/build_native.py rust     # Build Rust only
    python scripts/build_native.py cpp      # Build C++ only
    python scripts/build_native.py --check  # Check availability only

Requirements:
    Rust: cargo, maturin (pip install maturin)
    C++:  cmake, pybind11 (pip install pybind11), C++ compiler
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Project root directory
ROOT = Path(__file__).parent.parent.absolute()


def run_command(cmd: list, cwd: Path = None, check: bool = True) -> bool:
    """Run a command and return success status."""
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=check,
            capture_output=True,
            text=True,
        )
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Command failed: {' '.join(cmd)}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False
    except FileNotFoundError:
        print(f"Command not found: {cmd[0]}")
        return False


def check_rust_toolchain() -> bool:
    """Check if Rust toolchain is available."""
    print("Checking Rust toolchain...")

    # Check cargo
    if not shutil.which("cargo"):
        print("  [MISSING] cargo - Install from https://rustup.rs/")
        return False
    print("  [OK] cargo")

    # Check maturin
    try:
        subprocess.run(
            [sys.executable, "-m", "maturin", "--version"],
            capture_output=True,
            check=True,
        )
        print("  [OK] maturin")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  [MISSING] maturin - Install with: pip install maturin")
        return False

    return True


def check_cpp_toolchain() -> bool:
    """Check if C++ toolchain is available."""
    print("Checking C++ toolchain...")

    # Check cmake
    if not shutil.which("cmake"):
        print("  [MISSING] cmake - Install from https://cmake.org/download/")
        return False
    print("  [OK] cmake")

    # Check pybind11
    try:
        subprocess.run(
            [sys.executable, "-c", "import pybind11; print(pybind11.get_cmake_dir())"],
            capture_output=True,
            check=True,
        )
        print("  [OK] pybind11")
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("  [MISSING] pybind11 - Install with: pip install pybind11")
        return False

    # Check C++ compiler
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("cl")
    if not compiler:
        print("  [MISSING] C++ compiler (g++, clang++, or MSVC)")
        return False
    print(f"  [OK] C++ compiler: {compiler}")

    return True


def build_rust() -> bool:
    """Build Rust extensions with maturin."""
    print("\n" + "=" * 60)
    print("Building Rust extensions...")
    print("=" * 60)

    rust_dir = ROOT / "native" / "rust"

    if not rust_dir.exists():
        print(f"Rust directory not found: {rust_dir}")
        return False

    # Build with maturin in development mode
    success = run_command(
        [sys.executable, "-m", "maturin", "develop", "--release"],
        cwd=rust_dir,
    )

    if success:
        print("[OK] Rust extensions built successfully")
    else:
        print("[FAILED] Rust extensions build failed")

    return success


def build_cpp() -> bool:
    """Build C++ extensions with CMake."""
    print("\n" + "=" * 60)
    print("Building C++ extensions...")
    print("=" * 60)

    cpp_dir = ROOT / "native" / "cpp"
    build_dir = cpp_dir / "build"

    if not cpp_dir.exists():
        print(f"C++ directory not found: {cpp_dir}")
        return False

    # Create build directory
    build_dir.mkdir(exist_ok=True)

    # Configure with CMake
    print("Configuring with CMake...")
    configure_success = run_command(
        ["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"],
        cwd=build_dir,
    )

    if not configure_success:
        print("[FAILED] CMake configuration failed")
        return False

    # Build
    print("Building...")
    build_success = run_command(
        ["cmake", "--build", ".", "--config", "Release"],
        cwd=build_dir,
    )

    if build_success:
        # Copy built extension to native/cpp directory
        # Find the built file
        for ext in [".pyd", ".so", ".dylib"]:
            for built_file in build_dir.rglob(f"*_cpp_orderbook*{ext}"):
                dest = ROOT / "native" / "cpp" / built_file.name
                shutil.copy2(built_file, dest)
                print(f"Copied {built_file.name} to native/cpp/")
                break

        print("[OK] C++ extensions built successfully")
    else:
        print("[FAILED] C++ extensions build failed")

    return build_success


def verify_extensions() -> dict:
    """Verify which native extensions are available."""
    print("\n" + "=" * 60)
    print("Verifying native extensions...")
    print("=" * 60)

    status = {
        'rust_event_queue': False,
        'rust_indicators': False,
        'cpp_orderbook': False,
    }

    # Check Rust event queue
    try:
        from native.rust._backtester import RustEventQueue
        status['rust_event_queue'] = True
        print("  [OK] Rust EventQueue")
    except ImportError as e:
        print(f"  [--] Rust EventQueue: {e}")

    # Check Rust indicators
    try:
        from native.rust._backtester import sma, ema, rsi
        status['rust_indicators'] = True
        print("  [OK] Rust Indicators")
    except ImportError as e:
        print(f"  [--] Rust Indicators: {e}")

    # Check C++ orderbook
    try:
        from native.cpp._cpp_orderbook import OrderBook
        status['cpp_orderbook'] = True
        print("  [OK] C++ OrderBook")
    except ImportError as e:
        print(f"  [--] C++ OrderBook: {e}")

    return status


def main():
    parser = argparse.ArgumentParser(
        description="Build native extensions for the backtester"
    )
    parser.add_argument(
        "targets",
        nargs="*",
        choices=["rust", "cpp", "all"],
        default=["all"],
        help="What to build (default: all)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check toolchain availability",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify extension availability",
    )

    args = parser.parse_args()

    # Change to project root
    os.chdir(ROOT)

    # Add project to Python path
    sys.path.insert(0, str(ROOT))

    if args.verify:
        verify_extensions()
        return

    # Check toolchains
    rust_available = check_rust_toolchain()
    cpp_available = check_cpp_toolchain()

    if args.check:
        print("\nToolchain availability:")
        print(f"  Rust: {'Available' if rust_available else 'Not available'}")
        print(f"  C++:  {'Available' if cpp_available else 'Not available'}")
        return

    # Determine what to build
    targets = args.targets
    if "all" in targets:
        targets = ["rust", "cpp"]

    results = {}

    # Build Rust
    if "rust" in targets:
        if rust_available:
            results['rust'] = build_rust()
        else:
            print("\n[SKIP] Rust build skipped (toolchain not available)")
            results['rust'] = False

    # Build C++
    if "cpp" in targets:
        if cpp_available:
            results['cpp'] = build_cpp()
        else:
            print("\n[SKIP] C++ build skipped (toolchain not available)")
            results['cpp'] = False

    # Verify
    verify_extensions()

    # Summary
    print("\n" + "=" * 60)
    print("Build Summary")
    print("=" * 60)
    for target, success in results.items():
        status = "SUCCESS" if success else "FAILED"
        print(f"  {target}: {status}")

    # Exit with error if any build failed
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
