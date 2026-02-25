#!/usr/bin/env python3
"""
ASR Dashboard - Multi-Model Speech Recognition Application
Main entry point.
"""
import sys
import os
import warnings
import traceback
import time
import datetime

# Record application start time
APP_START_TIME = time.time()
APP_START_DATETIME = datetime.datetime.now()

# Suppress known non-critical warnings globally
warnings.filterwarnings('ignore', message='.*Triton kernels.*')
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*')
warnings.filterwarnings('ignore', message='.*CUDA toolkit.*')

# Suppress Qt plugin warnings (especially in WSL environment)
os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;qt.qpa.*=false")

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Enable ROCm experimental features (Flash Attention, Mem Efficient Attention)
# This improves performance on AMD GPUs and suppresses the warning messages
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

# Create output directory if not exists
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def setup_exception_handler():
    """Setup global exception handler to catch crashes."""
    def exception_hook(exc_type, exc_value, exc_traceback):
        """Handle uncaught exceptions."""
        # Don't handle keyboard interrupt
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return

        # Log the error
        error_msg = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        print("\n" + "=" * 50)
        print("❌ UNCAUGHT EXCEPTION:")
        print("=" * 50)
        print(error_msg)
        print("=" * 50)

        # Try to write to error log
        try:
            log_path = os.path.join(OUTPUT_DIR, "error.log")
            with open(log_path, 'a', encoding='utf-8') as f:
                import datetime
                f.write(f"\n{'=' * 50}\n")
                f.write(f"Time: {datetime.datetime.now()}\n")
                f.write(error_msg)
            print(f"Error logged to: {log_path}")
        except Exception:
            pass

        # Try to show error dialog if Qt is available
        try:
            from PyQt6.QtWidgets import QApplication, QMessageBox
            app = QApplication.instance()
            if app:
                QMessageBox.critical(
                    None,
                    "Application Error",
                    f"An unexpected error occurred:\n\n{exc_type.__name__}: {exc_value}\n\nCheck console for details."
                )
        except Exception:
            pass

    sys.excepthook = exception_hook


# Install exception handler early
setup_exception_handler()


def check_ffmpeg() -> bool:
    """Check if FFmpeg is installed and accessible."""
    import subprocess
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def print_startup_info():
    """Print startup information about available backends."""
    from src.utils.device import check_dependencies, get_device_info, get_best_gpu_index

    print("=" * 50)
    print("ASR Dashboard - Startup Check")
    print(f"🕒 Started at: {APP_START_DATETIME.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    # Check dependencies
    deps = check_dependencies()

    # PyTorch status
    if deps["pytorch"]:
        print(f"✅ PyTorch: {deps['pytorch_version']}")
    else:
        print("❌ PyTorch: Not installed")
        return

    # GPU backend status
    if deps["cuda"]:
        print(f"✅ CUDA: {deps['cuda_version']}")
    elif deps["rocm"]:
        print(f"✅ ROCm: {deps['rocm_version'] or 'detected'}")
    elif deps["xpu"]:
        print(f"✅ Intel XPU (IPEX): {deps['ipex_version']}")
    elif deps["directml"]:
        print(f"✅ DirectML: {deps['directml_version']}")
    else:
        print("ℹ️  GPU: Not available (CPU mode)")

    # Show all GPUs if multiple detected
    if deps["gpu_count"] > 1:
        best_idx = get_best_gpu_index()
        print(f"🔍 Detected {deps['gpu_count']} GPUs:")
        for gpu in deps["gpus"]:
            marker = " ⭐" if gpu["index"] == best_idx else ""
            cc_str = f", CC {gpu['compute_capability']}" if gpu.get('compute_capability') else ""
            mem_str = f", {gpu.get('memory_gb', '?')} GB" if gpu.get('memory_gb') else ""
            print(f"   GPU {gpu['index']}: {gpu['name']}{mem_str}{cc_str}{marker}")
        if best_idx is not None:
            print(f"   ⭐ = Auto-selected best GPU (cuda:{best_idx})")
        print(f"   💡 Tip: Select GPU in Settings > Model tab if auto-selection is wrong")
    elif deps["gpu_count"] == 1 and deps["gpus"]:
        gpu = deps["gpus"][0]
        cc_str = f", CC {gpu['compute_capability']}" if gpu.get('compute_capability') else ""
        mem_str = f", {gpu.get('memory_gb', '?')} GB" if gpu.get('memory_gb') else ""
        print(f"🖥️  GPU 0: {gpu['name']}{mem_str}{cc_str}")
    else:
        # CPU info
        device_info = get_device_info()
        print(f"🖥️  Device: {device_info.device_name} ({device_info.backend})")

    # FFmpeg status
    if deps["ffmpeg"]:
        print("✅ FFmpeg: Available")
    else:
        print("⚠️  FFmpeg: Not found - audio/video processing may fail!")
        print("   Install FFmpeg: https://ffmpeg.org/download.html")

    print("=" * 50)


def main():
    """Main application entry point."""
    # Suppress pydub warnings about ffmpeg (we handle this ourselves)
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="pydub")

    # Suppress amdsmi warnings
    warnings.filterwarnings("ignore", message=".*amdsmi.*")

    # Print startup info
    print_startup_info()

    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt, qInstallMessageHandler, QtMsgType
    from PyQt6.QtGui import QFont

    # Custom Qt message handler to suppress plugin warnings (WSL compatibility)
    def qt_message_handler(msg_type, context, message):
        """Custom Qt message handler to filter out plugin warnings."""
        # Suppress these annoying WSL-related warnings
        suppressed_messages = [
            "This plugin does not support setting window opacity",
            "This plugin does not support",
            "QXcbConnection",
            "Could not connect to display",
        ]

        # Check if message should be suppressed
        for suppressed in suppressed_messages:
            if suppressed in message:
                return  # Don't print this message

        # Print other messages normally
        if msg_type == QtMsgType.QtWarningMsg:
            print(f"Qt Warning: {message}")
        elif msg_type == QtMsgType.QtCriticalMsg:
            print(f"Qt Critical: {message}")
        elif msg_type == QtMsgType.QtFatalMsg:
            print(f"Qt Fatal: {message}")
        # Suppress debug and info messages

    # Install custom message handler
    qInstallMessageHandler(qt_message_handler)

    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Create application
    app = QApplication(sys.argv)
    app.setApplicationName("ASR Dashboard")
    app.setApplicationVersion("0.1.0")
    app.setOrganizationName("ASR-Dashboard")

    # Set default font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    # Apply Fluent Design theme
    from qfluentwidgets import setTheme, Theme, setThemeColor
    from PyQt6.QtGui import QColor
    setTheme(Theme.DARK)
    setThemeColor(QColor("#6366F1"))  # Indigo primary color

    # Create controller and main window
    from src.app_controller import AppController
    from src.ui.main_window import MainWindow

    controller = AppController()
    window = MainWindow(controller)
    window.show()

    # Calculate and print startup time
    startup_duration = time.time() - APP_START_TIME
    print("\n" + "=" * 50)
    print(f"✅ Application started successfully!")
    print(f"⏱️  Startup time: {startup_duration:.2f}s")
    print("=" * 50 + "\n")

    # Cleanup on exit
    def on_app_quit():
        """Handle application shutdown."""
        shutdown_time = datetime.datetime.now()
        total_runtime = time.time() - APP_START_TIME

        print("\n" + "=" * 50)
        print(f"👋 Application shutting down...")
        print(f"🕒 Shutdown at: {shutdown_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏱️  Total runtime: {_format_duration(total_runtime)}")
        print("=" * 50 + "\n")

        controller.cleanup()

    app.aboutToQuit.connect(on_app_quit)

    sys.exit(app.exec())


def _format_duration(seconds: float) -> str:
    """Format duration in human-readable format."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.0f}s"


if __name__ == "__main__":
    main()

