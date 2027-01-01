"""Run this first on a Colab GPU runtime to record the hardware/software environment.

Usage (in a Colab cell):
    !python scripts/inspect_environment.py

Prints a report to stdout; copy the output into docs/environment.md under the
"Colab GPU environment" section before starting any training run.
"""

import platform
import subprocess
import sys

import torch


def main():
    print("=" * 60)
    print("ENVIRONMENT REPORT")
    print("=" * 60)

    print(f"Python: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch: {torch.__version__}")

    try:
        import transformers
        print(f"transformers: {transformers.__version__}")
    except ImportError:
        print("transformers: NOT INSTALLED")

    try:
        import datasets
        print(f"datasets: {datasets.__version__}")
    except ImportError:
        print("datasets: NOT INSTALLED")

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version (torch built with): {torch.version.cuda}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"GPU total VRAM: {props.total_memory / 1e9:.2f} GB")
        print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

        try:
            nvidia_smi = subprocess.check_output(["nvidia-smi"], text=True)
            print("\n--- nvidia-smi ---")
            print(nvidia_smi)
        except Exception as e:
            print(f"nvidia-smi unavailable: {e}")
    else:
        print("WARNING: no GPU detected. Connect to a GPU runtime before training.")

    try:
        cpuinfo = subprocess.check_output(["cat", "/proc/cpuinfo"], text=True)
        model_lines = [l for l in cpuinfo.splitlines() if "model name" in l]
        print(f"\nCPU model: {model_lines[0].split(':')[1].strip() if model_lines else 'unknown'}")
    except Exception:
        pass

    try:
        free = subprocess.check_output(["free", "-h"], text=True)
        print("\n--- free -h ---")
        print(free)
    except Exception:
        pass

    print("=" * 60)
    print("REMINDER: also check the Colab Resources panel for the current CU")
    print("usage rate, and record it in PROGRESS.md's experiment ledger before")
    print("starting any training run.")
    print("=" * 60)


if __name__ == "__main__":
    main()
