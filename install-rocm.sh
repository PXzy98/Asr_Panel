#!/bin/bash
# ASR Dashboard - ROCm Installation Script
# =========================================
# This script installs all dependencies for AMD GPUs with ROCm
#
# Usage:
#   chmod +x install-rocm.sh
#   ./install-rocm.sh
#
# Requirements:
#   - ROCm 6.x installed on your system
#   - Python 3.10+
#   - pip

set -e

echo "=============================================="
echo "ASR Dashboard - ROCm Installation"
echo "=============================================="

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "Python version: $python_version"

# Check if ROCm is installed
if command -v rocminfo &> /dev/null; then
    echo "✅ ROCm detected"
    rocminfo | grep "Name:" | head -5
else
    echo "⚠️  ROCm not found. Please install ROCm first:"
    echo "   https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html"
    exit 1
fi

# Detect ROCm version
rocm_version=$(cat /opt/rocm/.info/version 2>/dev/null || echo "unknown")
echo "ROCm version: $rocm_version"

# Determine PyTorch ROCm version to use
# As of Dec 2024, PyTorch supports up to ROCm 6.2
echo ""
echo "Installing PyTorch with ROCm support..."
echo "Note: Using ROCm 6.2 wheels (latest available for PyTorch)"
echo ""

# Install PyTorch with ROCm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# Verify PyTorch ROCm installation
echo ""
echo "Verifying PyTorch ROCm installation..."
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
    print(f'ROCm/HIP version: {torch.version.hip}')
"

# Install other requirements
echo ""
echo "Installing other dependencies..."
pip install -r requirements-rocm.txt

# Check FFmpeg
echo ""
if command -v ffmpeg &> /dev/null; then
    echo "✅ FFmpeg detected"
else
    echo "⚠️  FFmpeg not found. Please install FFmpeg:"
    echo "   sudo apt install ffmpeg"
fi

echo ""
echo "=============================================="
echo "Installation complete!"
echo "=============================================="
echo ""
echo "To run the application:"
echo "   python main.py"
echo ""
echo "If you encounter GPU issues, try setting:"
echo "   export HSA_OVERRIDE_GFX_VERSION=11.0.0  # For RX 7000 series"
echo "   export HSA_OVERRIDE_GFX_VERSION=10.3.0  # For RX 6000 series"
echo ""

