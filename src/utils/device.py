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
    device_index: Optional[int] = None  # GPU index (0, 1, ...)


@dataclass
class GPUInfo:
    """Information about a single GPU."""
    index: int
    name: str
    memory_total: int  # bytes
    memory_free: int  # bytes
    compute_capability: Optional[Tuple[int, int]] = None  # (major, minor) for NVIDIA
    backend: str = "cuda"  # "cuda", "hip", "xpu", "directml"

    @property
    def device_string(self) -> str:
        """Get PyTorch device string like 'cuda:0'."""
        if self.backend in ("cuda", "hip"):
            return f"cuda:{self.index}"
        elif self.backend == "xpu":
            return f"xpu:{self.index}"
        return f"cuda:{self.index}"

    @property
    def memory_total_gb(self) -> float:
        return self.memory_total / (1024 ** 3)

    @property
    def memory_free_gb(self) -> float:
        return self.memory_free / (1024 ** 3)


def get_all_gpu_info() -> List[GPUInfo]:
    """
    Get information about all available GPUs.

    Returns:
        List of GPUInfo for each detected GPU.
    """
    gpus = []

    try:
        import torch

        # Check CUDA/ROCm GPUs
        if torch.cuda.is_available():
            is_rocm = _is_rocm()
            backend = "hip" if is_rocm else "cuda"

            for i in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(i)
                    props = torch.cuda.get_device_properties(i)
                    memory_total = props.total_memory
                    try:
                        memory_free = memory_total - torch.cuda.memory_allocated(i)
                    except Exception:
                        memory_free = memory_total

                    cc = None
                    if not is_rocm:
                        try:
                            cc = (props.major, props.minor)
                        except Exception:
                            pass

                    gpus.append(GPUInfo(
                        index=i,
                        name=name,
                        memory_total=memory_total,
                        memory_free=memory_free,
                        compute_capability=cc,
                        backend=backend,
                    ))
                except Exception as e:
                    print(f"Warning: Failed to get info for GPU {i}: {e}")

        # Check Intel XPU
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            for i in range(torch.xpu.device_count()):
                try:
                    name = torch.xpu.get_device_name(i)
                    props = torch.xpu.get_device_properties(i)
                    memory_total = props.total_memory
                    memory_free = memory_total - torch.xpu.memory_allocated(i)
                    gpus.append(GPUInfo(
                        index=i,
                        name=name,
                        memory_total=memory_total,
                        memory_free=memory_free,
                        backend="xpu",
                    ))
                except Exception:
                    pass

    except ImportError:
        pass

    return gpus


def get_best_gpu_index() -> Optional[int]:
    """
    Select the best GPU when multiple GPUs are present.

    Selection priority:
    1. Higher compute capability (newer architecture)
    2. More total memory
    3. Lower index as tiebreaker

    Returns:
        Best GPU index, or None if no GPU available.
    """
    gpus = get_all_gpu_info()
    if not gpus:
        return None

    if len(gpus) == 1:
        return gpus[0].index

    # Sort by: compute capability (desc), memory (desc), index (asc)
    def gpu_score(gpu: GPUInfo):
        cc_major = gpu.compute_capability[0] if gpu.compute_capability else 0
        cc_minor = gpu.compute_capability[1] if gpu.compute_capability else 0
        return (cc_major, cc_minor, gpu.memory_total, -gpu.index)

    best = max(gpus, key=gpu_score)
    return best.index


def _is_rocm() -> bool:
    """Internal check for ROCm without recursion."""
    try:
        import torch
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            return True
        if 'rocm' in torch.__version__.lower():
            return True
    except Exception:
        pass
    return False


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


def get_torch_device(preferred_device: Optional[str] = None) -> str:
    """
    Get the best available PyTorch device string.

    Args:
        preferred_device: Preferred device string (e.g., "cuda:1", "cuda:0", "cpu").
            If None or "auto", auto-selects the best GPU.

    Returns:
        Device string: "cuda:N" for NVIDIA/ROCm, "xpu:N" for Intel, "dml" for DirectML, "cpu" otherwise.
    """
    try:
        import torch

        # If a specific device is requested, validate and return it
        if preferred_device and preferred_device not in ("auto", "cuda", ""):
            # Specific device like "cuda:0", "cuda:1", "cpu", "xpu:0"
            if preferred_device == "cpu":
                return "cpu"
            if preferred_device.startswith("cuda:"):
                if torch.cuda.is_available():
                    try:
                        idx = int(preferred_device.split(":")[1])
                    except Exception:
                        print(f"Warning: Invalid CUDA device format '{preferred_device}', auto-selecting...")
                        idx = -1
                    if idx < torch.cuda.device_count():
                        return preferred_device
                    else:
                        print(f"Warning: {preferred_device} not available (only {torch.cuda.device_count()} GPUs), auto-selecting...")
                else:
                    print(f"Warning: CUDA not available, falling back to CPU")
                    return "cpu"
            if preferred_device.startswith("xpu:"):
                if is_xpu_available():
                    return preferred_device
            if preferred_device == "dml":
                if is_directml_available():
                    return "dml"
            if preferred_device.startswith("privateuseone:"):
                if is_directml_available():
                    return "dml"

        # Explicit CUDA request should stay on CUDA when available
        if preferred_device == "cuda":
            if torch.cuda.is_available():
                best_idx = get_best_gpu_index()
                return f"cuda:{best_idx}" if best_idx is not None else "cuda:0"
            return "cpu"

        # Auto-select best device

        # Check CUDA/ROCm - select best GPU
        if torch.cuda.is_available():
            best_idx = get_best_gpu_index()
            if best_idx is not None:
                device_str = f"cuda:{best_idx}"
                if torch.cuda.device_count() > 1:
                    gpu_name = torch.cuda.get_device_name(best_idx)
                    print(f"🎯 Auto-selected GPU {best_idx}: {gpu_name}")
                return device_str
            return "cuda:0"

        # Check Intel XPU
        if is_xpu_available():
            return "xpu:0"

        # Check DirectML (fallback when CUDA/XPU are unavailable)
        if is_directml_available():
            return "dml"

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
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            return True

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
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            return True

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


def get_device_info(device_index: Optional[int] = None) -> DeviceInfo:
    """
    Get detailed information about the compute device.

    Args:
        device_index: Specific GPU index to query. If None, uses best GPU.

    Returns:
        DeviceInfo with device details.
    """
    try:
        import torch

        # Check CUDA/ROCm
        if torch.cuda.is_available():
            # Use specified index or auto-select best
            idx = device_index if device_index is not None else (get_best_gpu_index() or 0)
            device_name = torch.cuda.get_device_name(idx)

            # Determine if ROCm or CUDA
            if is_rocm_available():
                device_type = "rocm"
                backend = "hip"
            else:
                device_type = "cuda"
                backend = "cuda"

            # Get memory info
            try:
                memory_total = torch.cuda.get_device_properties(idx).total_memory
                memory_free = memory_total - torch.cuda.memory_allocated(idx)
            except Exception:
                memory_total = None
                memory_free = None

            return DeviceInfo(
                device_type=device_type,
                device_name=device_name,
                is_available=True,
                backend=backend,
                memory_total=memory_total,
                memory_free=memory_free,
                device_index=idx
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
                memory_free=memory_free,
                device_index=0
            )

        # Check DirectML
        if is_directml_available():
            try:
                import torch_directml
                device_name = "DirectML GPU"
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
        device: Device string ("cuda:N", "xpu:N", "dml", "cpu") or None for auto-detect.

    Returns:
        Compute type string: "float16", "int8", "float32", etc.
    """
    if device is None:
        device = get_torch_device()

    if device == "cpu":
        return "int8"  # CPU works best with int8 quantization

    if device == "dml":
        return "float16"  # DirectML works well with float16

    if device.startswith("xpu"):
        return "float16"  # Intel XPU supports float16

    try:
        import torch
        if torch.cuda.is_available():
            # Extract device index
            if ":" in device:
                idx = int(device.split(":")[1])
            else:
                idx = 0

            # Check compute capability for NVIDIA
            if not is_rocm_available():
                capability = torch.cuda.get_device_capability(idx)
                # Ampere (8.x) and newer support better mixed precision
                if capability[0] >= 7:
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


def get_gpu_memory_info(device_index: int = 0) -> Tuple[Optional[int], Optional[int]]:
    """
    Get GPU memory information.

    Args:
        device_index: GPU index to query.

    Returns:
        Tuple of (total_memory, free_memory) in bytes, or (None, None) if unavailable.
    """
    try:
        import torch

        if torch.cuda.is_available():
            if device_index < torch.cuda.device_count():
                total = torch.cuda.get_device_properties(device_index).total_memory
                allocated = torch.cuda.memory_allocated(device_index)
                free = total - allocated
                return total, free

        if is_xpu_available():
            try:
                total = torch.xpu.get_device_properties(device_index).total_memory
                allocated = torch.xpu.memory_allocated(device_index)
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
        "gpu_count": 0,
        "gpus": [],
    }

    # Check PyTorch
    try:
        import torch
        status["pytorch"] = True
        status["pytorch_version"] = torch.__version__

        if torch.cuda.is_available():
            status["gpu_count"] = torch.cuda.device_count()

            if is_rocm_available():
                status["rocm"] = True
                if hasattr(torch.version, 'hip'):
                    status["rocm_version"] = torch.version.hip
            else:
                status["cuda"] = True
                status["cuda_version"] = torch.version.cuda

            # Collect info for all GPUs
            for i in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(i)
                    props = torch.cuda.get_device_properties(i)
                    mem_gb = props.total_memory / (1024 ** 3)
                    cc = None
                    if not is_rocm_available():
                        cc = f"{props.major}.{props.minor}"
                    status["gpus"].append({
                        "index": i,
                        "name": name,
                        "memory_gb": round(mem_gb, 1),
                        "compute_capability": cc,
                    })
                except Exception:
                    status["gpus"].append({"index": i, "name": "Unknown"})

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

