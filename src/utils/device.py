"""
Device Detection Utilities
Handles detection and selection of compute devices (CUDA, ROCm, Intel XPU, DirectML, CPU).
"""
from typing import Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class DeviceInfo:
    """Information about the compute device."""
    device_type: str  # "cuda", "rocm", "xpu", "directml", "cpu"
    device_name: str  # GPU name or "CPU"
    is_available: bool
    backend: str  # "cuda", "hip", "xpu", "directml", "cpu"
    memory_total: Optional[int] = None  # Total memory in bytes
    memory_free: Optional[int] = None  # Free memory in bytes


def get_available_backends() -> List[str]:
    """
    Get list of available compute backends.

    Returns:
        List of available backend names.
    """
    backends = ["cpu"]  # CPU is always available

    try:
        import torch
        if torch.cuda.is_available():
            if is_rocm_available():
                backends.append("rocm")
            else:
                backends.append("cuda")
    except ImportError:
        pass

    if is_xpu_available():
        backends.append("xpu")

    if is_directml_available():
        backends.append("directml")

    return backends


def get_torch_device() -> str:
    """
    Get the best available PyTorch device string.

    Returns:
        Device string: "cuda" for NVIDIA/ROCm, "xpu" for Intel, "dml" for DirectML, "cpu" otherwise.
        Note: ROCm uses "cuda" as device string in PyTorch.
        Note: DirectML uses "dml" device string.
    """
    try:
        import torch

        # Check DirectML first on Windows (AMD GPU support)
        if is_directml_available():
            return "dml"

        # Check CUDA/ROCm
        if torch.cuda.is_available():
            return "cuda"

        # Check Intel XPU
        if is_xpu_available():
            return "xpu"


        return "cpu"
    except ImportError:
        return "cpu"


def is_rocm_available() -> bool:
    """
    Check if ROCm (AMD GPU) is available.

    Returns:
        True if ROCm is available, False otherwise.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return False

        # Check if using ROCm backend
        # PyTorch compiled with ROCm will have hip in version or use HIP runtime
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            return True

        # Alternative check: ROCm version of PyTorch
        if 'rocm' in torch.__version__.lower():
            return True

        # Check device name for AMD
        try:
            device_name = torch.cuda.get_device_name(0).lower()
            amd_keywords = ['amd', 'radeon', 'rx ', 'vega', 'navi', 'gfx']
            if any(keyword in device_name for keyword in amd_keywords):
                return True
        except Exception:
            pass

        return False
    except ImportError:
        return False


def is_cuda_available() -> bool:
    """
    Check if NVIDIA CUDA is available.

    Returns:
        True if CUDA (NVIDIA) is available, False otherwise.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return False

        # If ROCm is detected, this is not NVIDIA CUDA
        if is_rocm_available():
            return False

        return True
    except ImportError:
        return False


def is_xpu_available() -> bool:
    """
    Check if Intel XPU (via Intel Extension for PyTorch - IPEX) is available.

    Returns:
        True if Intel XPU is available, False otherwise.
    """
    try:
        import torch
        # Check for Intel Extension for PyTorch (IPEX)
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            return True

        # Alternative: try importing intel_extension_for_pytorch
        try:
            import intel_extension_for_pytorch as ipex
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                return True
        except ImportError:
            pass

        return False
    except ImportError:
        return False


def is_directml_available() -> bool:
    """
    Check if DirectML is available (Windows GPU acceleration).

    Returns:
        True if DirectML is available, False otherwise.
    """
    try:
        import torch_directml
        return True
    except ImportError:
        return False


def get_directml_device():
    """
    Get DirectML device for PyTorch.

    Returns:
        DirectML device or None if not available.
    """
    try:
        import torch_directml
        return torch_directml.device()
    except ImportError:
        return None


def get_device_info() -> DeviceInfo:
    """
    Get detailed information about the compute device.

    Returns:
        DeviceInfo with device details.
    """
    try:
        import torch

        # Check CUDA/ROCm
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)

            # Determine if ROCm or CUDA
            if is_rocm_available():
                device_type = "rocm"
                backend = "hip"
            else:
                device_type = "cuda"
                backend = "cuda"

            # Get memory info
            try:
                memory_total = torch.cuda.get_device_properties(0).total_memory
                memory_free = memory_total - torch.cuda.memory_allocated(0)
            except Exception:
                memory_total = None
                memory_free = None

            return DeviceInfo(
                device_type=device_type,
                device_name=device_name,
                is_available=True,
                backend=backend,
                memory_total=memory_total,
                memory_free=memory_free
            )

        # Check Intel XPU
        if is_xpu_available():
            try:
                device_name = torch.xpu.get_device_name(0)
                memory_total = torch.xpu.get_device_properties(0).total_memory
                memory_free = memory_total - torch.xpu.memory_allocated(0)
            except Exception:
                device_name = "Intel GPU"
                memory_total = None
                memory_free = None

            return DeviceInfo(
                device_type="xpu",
                device_name=device_name,
                is_available=True,
                backend="xpu",
                memory_total=memory_total,
                memory_free=memory_free
            )

        # Check DirectML
        if is_directml_available():
            try:
                import torch_directml
                # DirectML doesn't expose detailed device info easily
                device_name = "DirectML GPU"
                # Try to get device name from Windows
                try:
                    import subprocess
                    result = subprocess.run(
                        ['wmic', 'path', 'win32_VideoController', 'get', 'name'],
                        capture_output=True, text=True, timeout=5
                    )
                    lines = [l.strip() for l in result.stdout.strip().split('\n') if l.strip() and l.strip() != 'Name']
                    if lines:
                        device_name = f"DirectML ({lines[0]})"
                except Exception:
                    pass
            except Exception:
                device_name = "DirectML GPU"

            return DeviceInfo(
                device_type="directml",
                device_name=device_name,
                is_available=True,
                backend="directml",
                memory_total=None,
                memory_free=None
            )

        # CPU fallback
        cpu_name = _get_cpu_name()
        return DeviceInfo(
            device_type="cpu",
            device_name=cpu_name,
            is_available=True,
            backend="cpu"
        )
    except ImportError:
        return DeviceInfo(
            device_type="cpu",
            device_name="CPU (PyTorch not installed)",
            is_available=False,
            backend="cpu"
        )


def _get_cpu_name() -> str:
    """Get CPU model name."""
    try:
        import platform
        cpu_info = platform.processor()
        if cpu_info:
            return f"CPU ({cpu_info})"
    except Exception:
        pass
    return "CPU"


def get_device_display_string() -> str:
    """
    Get a human-readable string describing the current device.

    Returns:
        Display string like "🚀 GPU: NVIDIA RTX 4090 (CUDA)" or
        "🚀 GPU: AMD RX 7900 XTX (ROCm)" or
        "🚀 GPU: Intel Arc A770 (XPU)"
    """
    info = get_device_info()

    if info.device_type == "cuda":
        return f"🚀 GPU: {info.device_name} (CUDA)"
    elif info.device_type == "rocm":
        return f"🚀 GPU: {info.device_name} (ROCm)"
    elif info.device_type == "xpu":
        return f"🚀 GPU: {info.device_name} (Intel XPU)"
    elif info.device_type == "directml":
        return f"🚀 GPU: {info.device_name}"
    elif info.is_available:
        return f"💻 {info.device_name}"
    else:
        return "❌ PyTorch not installed"


def get_optimal_compute_type(device: str = None) -> str:
    """
    Get the optimal compute type for the device.

    Args:
        device: Device string ("cuda", "xpu", "dml", "cpu") or None for auto-detect.

    Returns:
        Compute type string: "float16", "int8", "float32", etc.
    """
    if device is None:
        device = get_torch_device()

    if device == "cpu":
        return "int8"  # CPU works best with int8 quantization

    if device == "dml":
        return "float16"  # DirectML works well with float16

    if device == "xpu":
        return "float16"  # Intel XPU supports float16

    try:
        import torch
        if torch.cuda.is_available():
            # Check compute capability for NVIDIA
            if not is_rocm_available():
                capability = torch.cuda.get_device_capability(0)
                # Ampere (8.x) and newer support better mixed precision
                if capability[0] >= 8:
                    return "float16"
                elif capability[0] >= 7:
                    return "float16"
                else:
                    return "float32"
            else:
                # ROCm - float16 generally works well on modern AMD GPUs
                return "float16"
    except Exception:
        pass

    return "float16"


def clear_gpu_cache():
    """Clear GPU memory cache for CUDA, ROCm, and Intel XPU."""
    try:
        import torch

        # Clear CUDA/ROCm cache
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Warning: Failed to empty CUDA cache: {e}")

            try:
                if is_rocm_available():
                    torch.cuda.synchronize()
            except Exception as e:
                print(f"Warning: Failed to synchronize CUDA: {e}")

        # Clear Intel XPU cache
        if is_xpu_available():
            try:
                torch.xpu.empty_cache()
            except Exception as e:
                print(f"Warning: Failed to empty XPU cache: {e}")

    except ImportError:
        pass
    except Exception as e:
        print(f"Warning: Error in clear_gpu_cache: {e}")


def get_gpu_memory_info() -> Tuple[Optional[int], Optional[int]]:
    """
    Get GPU memory information.

    Returns:
        Tuple of (total_memory, free_memory) in bytes, or (None, None) if unavailable.
    """
    try:
        import torch

        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            allocated = torch.cuda.memory_allocated(0)
            free = total - allocated
            return total, free

        if is_xpu_available():
            try:
                total = torch.xpu.get_device_properties(0).total_memory
                allocated = torch.xpu.memory_allocated(0)
                free = total - allocated
                return total, free
            except Exception:
                pass

    except Exception:
        pass
    return None, None


def format_memory_size(size_bytes: Optional[int]) -> str:
    """Format memory size in human-readable format."""
    if size_bytes is None:
        return "N/A"

    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} PB"


def check_dependencies() -> dict:
    """
    Check status of all compute-related dependencies.

    Returns:
        Dictionary with dependency status.
    """
    status = {
        "pytorch": False,
        "pytorch_version": None,
        "cuda": False,
        "cuda_version": None,
        "rocm": False,
        "rocm_version": None,
        "xpu": False,
        "ipex_version": None,
        "directml": False,
        "directml_version": None,
        "ffmpeg": False,
    }

    # Check PyTorch
    try:
        import torch
        status["pytorch"] = True
        status["pytorch_version"] = torch.__version__

        if torch.cuda.is_available():
            if is_rocm_available():
                status["rocm"] = True
                if hasattr(torch.version, 'hip'):
                    status["rocm_version"] = torch.version.hip
            else:
                status["cuda"] = True
                status["cuda_version"] = torch.version.cuda
    except ImportError:
        pass

    # Check Intel XPU
    try:
        import intel_extension_for_pytorch as ipex
        status["xpu"] = is_xpu_available()
        status["ipex_version"] = ipex.__version__
    except ImportError:
        pass

    # Check DirectML
    try:
        import torch_directml
        status["directml"] = True
        status["directml_version"] = getattr(torch_directml, '__version__', 'unknown')
    except ImportError:
        pass

    # Check FFmpeg
    try:
        import subprocess
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, timeout=5)
        status["ffmpeg"] = result.returncode == 0
    except Exception:
        status["ffmpeg"] = False

    return status


