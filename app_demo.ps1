# 胸部X光辅助诊断系统启动脚本
# 用法: powershell -ExecutionPolicy Bypass -File app_demo.ps1

$ErrorActionPreference = "Stop"

Write-Host "=========================================="
Write-Host "  胸部X光多模态辅助诊断系统 - 启动脚本"
Write-Host "=========================================="

# 检查 uv
Write-Host "`n[1/3] 检查 uv 环境..."
try {
    uv --version | Out-Null
} catch {
    Write-Error "uv 未安装，请先安装 uv: https://docs.astral.sh/uv/"
}

# 启动后端
Write-Host "`n[2/3] 启动 FastAPI 后端 (http://localhost:8000)..."
Write-Host "     Swagger 文档: http://localhost:8000/docs"

Set-Location "$PSScriptRoot\backend"

# 使用 uv run 启动，自动读取根目录 pyproject.toml 的依赖
uv run python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
