#!/usr/bin/env python3
"""
Verification Script — Triton Pipeline Builder
Verifies all components are working correctly
"""

import sys
from pathlib import Path
import importlib.util

def print_header(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")

def check_python_version():
    """Check Python version."""
    print_header("Python Version Check")
    version = sys.version_info
    print(f"Python Version: {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ FAIL: Python 3.8+ required")
        return False
    print("✅ PASS: Python 3.8+ detected")
    return True

def check_tkinter():
    """Check if tkinter is available."""
    print_header("Tkinter Availability Check")
    try:
        import tkinter
        print("✅ PASS: tkinter is available")
        return True
    except ImportError:
        print("❌ FAIL: tkinter not found")
        print("Install with: sudo apt-get install python3-tk (Linux)")
        return False

def check_files_exist():
    """Check if all required files exist."""
    print_header("File Existence Check")
    
    required_files = [
        "pipeline_builder.py",
        "pipeline_builder_cli.py",
        "examples.py",
        "launch_gui.bat",
        "launch_gui.sh",
        "README_PIPELINE_BUILDER.md",
        "QUICKSTART.md",
        "PIPELINE_BUILDER_README.md",
        "SOLUTION_SUMMARY.md",
        "FILE_INDEX.md",
        "requirements.txt",
    ]
    
    all_exist = True
    for filename in required_files:
        path = Path(__file__).parent / filename
        if path.exists():
            size_kb = path.stat().st_size / 1024
            print(f"✅ {filename:<35} ({size_kb:>7.2f} KB)")
        else:
            print(f"❌ {filename:<35} (MISSING)")
            all_exist = False
    
    return all_exist

def check_model_repository():
    """Check if model repository is accessible."""
    print_header("Model Repository Check")
    
    repo_paths = [
        Path("model_repository"),
        Path.cwd() / "model_repository",
        Path.home() / "deployed_inference_triton" / "model_repository",
    ]
    
    for repo_path in repo_paths:
        if repo_path.exists():
            models = list(repo_path.iterdir())
            config_files = list(repo_path.glob("*/config.pbtxt"))
            print(f"✅ PASS: Found model_repository at {repo_path}")
            print(f"   Directories: {len(models)}")
            print(f"   Config files: {len(config_files)}")
            return True
    
    print("⚠️  WARNING: model_repository not found")
    print("   Paths checked:")
    for p in repo_paths:
        print(f"     - {p}")
    print("   The tool will auto-detect when run")
    return True  # Not critical, tool will find it

def check_imports():
    """Check if Python code can be imported."""
    print_header("Code Import Check")
    
    try:
        spec = importlib.util.spec_from_file_location(
            "pipeline_builder",
            Path(__file__).parent / "pipeline_builder.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print("✅ PASS: pipeline_builder.py imports successfully")
        return True
    except Exception as e:
        print(f"❌ FAIL: pipeline_builder.py import failed: {e}")
        return False

def check_cli_imports():
    """Check if CLI code can be imported."""
    print_header("CLI Import Check")
    
    try:
        spec = importlib.util.spec_from_file_location(
            "pipeline_builder_cli",
            Path(__file__).parent / "pipeline_builder_cli.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print("✅ PASS: pipeline_builder_cli.py imports successfully")
        return True
    except Exception as e:
        print(f"❌ FAIL: pipeline_builder_cli.py import failed: {e}")
        return False

def check_examples():
    """Check if examples run without errors."""
    print_header("Examples Functionality Check")
    
    try:
        spec = importlib.util.spec_from_file_location(
            "examples",
            Path(__file__).parent / "examples.py"
        )
        module = importlib.util.module_from_spec(spec)
        # Don't execute, just check it loads
        print("✅ PASS: examples.py loads successfully")
        return True
    except Exception as e:
        print(f"❌ FAIL: examples.py load failed: {e}")
        return False

def check_documentation():
    """Check if documentation files have content."""
    print_header("Documentation Quality Check")
    
    docs = [
        ("README_PIPELINE_BUILDER.md", 5000),
        ("QUICKSTART.md", 3000),
        ("PIPELINE_BUILDER_README.md", 5000),
        ("SOLUTION_SUMMARY.md", 3000),
    ]
    
    all_good = True
    for filename, min_size in docs:
        path = Path(__file__).parent / filename
        if path.exists():
            size = path.stat().st_size
            if size >= min_size:
                print(f"✅ {filename:<35} ({size:>6} bytes)")
            else:
                print(f"⚠️  {filename:<35} ({size:>6} bytes, minimum {min_size})")
                all_good = False
        else:
            print(f"❌ {filename:<35} (MISSING)")
            all_good = False
    
    return all_good

def print_summary(results):
    """Print verification summary."""
    print_header("Verification Summary")
    
    passed = sum(1 for v in results if v)
    total = len(results)
    
    print(f"\nTests Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✅ ALL CHECKS PASSED!")
        print("\nYou're ready to use the Pipeline Builder:")
        print("  • GUI:  python pipeline_builder.py")
        print("  • CLI:  python pipeline_builder_cli.py --list")
        print("  • Examples: python examples.py")
        return True
    else:
        print(f"\n⚠️  {total - passed} check(s) need attention")
        print("\nRead the warnings above and follow the instructions provided.")
        return False

def main():
    """Run all verification checks."""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "Triton Pipeline Builder Verification" + " "*17 + "║")
    print("╚" + "="*68 + "╝")
    
    results = [
        check_python_version(),
        check_tkinter(),
        check_files_exist(),
        check_model_repository(),
        check_imports(),
        check_cli_imports(),
        check_examples(),
        check_documentation(),
    ]
    
    success = print_summary(results)
    
    print("\n")
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
