# 安装人声分离工具（替代 SpeechBrain）

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  安装人声分离工具 (替代 SpeechBrain)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 检查 Python 版本
Write-Host "检查 Python 版本..." -ForegroundColor Yellow
python --version
Write-Host ""

# 步骤 1: 安装 Transformers Whisper（AMD GPU 优化）
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "步骤 1: 安装 Transformers Whisper (AMD GPU 优化)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "用于语音识别，完美支持 AMD Radeon RX 9070 XT" -ForegroundColor Gray
Write-Host ""

pip install transformers>=4.35.0 accelerate>=0.25.0

Write-Host ""
Write-Host "✅ Transformers Whisper 安装完成" -ForegroundColor Green
Write-Host ""

# 步骤 2: 安装 Asteroid（人声分离）
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "步骤 2: 安装 Asteroid (音频源分离)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "替代 SpeechBrain，用于人声、音乐、噪音分离" -ForegroundColor Gray
Write-Host ""

pip install asteroid soundfile

Write-Host ""
Write-Host "✅ Asteroid 安装完成" -ForegroundColor Green
Write-Host ""

# 步骤 3: 可选安装 Spleeter
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "步骤 3: 安装 Spleeter (可选的人声分离工具)" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$install_spleeter = Read-Host "是否安装 Spleeter？(y/N)"
if ($install_spleeter -eq "y" -or $install_spleeter -eq "Y") {
    pip install spleeter
    Write-Host "✅ Spleeter 安装完成" -ForegroundColor Green
} else {
    Write-Host "⏭️  跳过 Spleeter 安装" -ForegroundColor Yellow
}

Write-Host ""

# 验证安装
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "验证安装" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

python -c "import transformers; print('✅ transformers', transformers.__version__)" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "❌ transformers 未安装" -ForegroundColor Red }

python -c "import torch; print('✅ torch', torch.__version__)" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "❌ torch 未安装" -ForegroundColor Red }

python -c "import asteroid; print('✅ asteroid 已安装')" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "⚠️  asteroid 未安装" -ForegroundColor Yellow }

python -c "import soundfile; print('✅ soundfile 已安装')" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "⚠️  soundfile 未安装" -ForegroundColor Yellow }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "安装完成！" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "主要功能:" -ForegroundColor Cyan
Write-Host "  ✅ Transformers Whisper - 语音识别 (AMD GPU 优化)" -ForegroundColor White
Write-Host "  ✅ Asteroid - 人声分离 (替代 SpeechBrain)" -ForegroundColor White
Write-Host "  ✅ Silero VAD - 语音活动检测" -ForegroundColor White
Write-Host ""
Write-Host "运行测试: python test_new_models.py" -ForegroundColor Cyan
Write-Host "启动程序: python main.py" -ForegroundColor Cyan
Write-Host ""
