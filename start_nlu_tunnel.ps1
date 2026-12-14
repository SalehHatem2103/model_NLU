<#
.SYNOPSIS
    Start SANAD NLU API with Cloudflare Quick Tunnel

.DESCRIPTION
    This script starts the SANAD NLU API server and a Cloudflare Quick Tunnel
    to expose it via a public HTTPS URL.

.NOTES
    - Requires: Python 3.11+, cloudflared, models in ./models/
    - Models must be present locally (not included in repo)
    - Cloudflare Quick Tunnel is temporary (no uptime guarantee)
#>

param(
    [string]$ApiPort = 8010,
    [string]$PythonCmd = "py",
    [string]$CloudflaredPath = "C:\Program Files (x86)\cloudflared\cloudflared.exe",
    [string]$ProjectPath = "E:\code\python\sanad_ai",
    [string]$ApiKey = ""
)

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "SANAD NLU API + Cloudflare Quick Tunnel" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Check cloudflared exists
if (-not (Test-Path $CloudflaredPath)) {
    Write-Error "cloudflared not found at: $CloudflaredPath"
    Write-Host "Install from: https://github.com/cloudflare/cloudflared/releases" -ForegroundColor Yellow
    exit 1
}

# Check project path
if (-not (Test-Path $ProjectPath)) {
    Write-Error "Project not found at: $ProjectPath"
    exit 1
}

# Check models exist
$modelsPath = Join-Path $ProjectPath "models"
$arbertPath = Join-Path $modelsPath "ARBERTv2_C_inv_freq"
$kandilPath = Join-Path $modelsPath "kandil7_marbert"

if (-not (Test-Path $arbertPath) -or -not (Test-Path $kandilPath)) {
    Write-Error "Model directories not found!"
    Write-Host "Expected:" -ForegroundColor Yellow
    Write-Host "  $arbertPath" -ForegroundColor Yellow
    Write-Host "  $kandilPath" -ForegroundColor Yellow
    exit 1
}

Write-Host "[OK] Models found" -ForegroundColor Green
Write-Host "  ARBERTv2: $arbertPath" -ForegroundColor Gray
Write-Host "  Kandil7:  $kandilPath" -ForegroundColor Gray
Write-Host ""

# Set API key if provided
if ($ApiKey) {
    $env:API_KEY = $ApiKey
    Write-Host "[OK] API_KEY set" -ForegroundColor Green
} else {
    Write-Host "[WARN] No API_KEY set - authentication disabled" -ForegroundColor Yellow
}

# Start API Server
Write-Host "" -ForegroundColor Cyan
Write-Host "Starting SANAD NLU API on port $ApiPort..." -ForegroundColor Cyan
Write-Host ""

$apiProcess = Start-Process -FilePath $PythonCmd -ArgumentList "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", $ApiPort, "--log-level", "info" -WorkingDirectory $ProjectPath -PassThru -WindowStyle Hidden

# Wait for API to be ready
Write-Host "Waiting for API to start..." -ForegroundColor Yellow
$apiReady = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/health" -Method Get -ErrorAction Stop
        if ($response.status -eq "healthy") {
            $apiReady = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if (-not $apiReady) {
    Write-Error "API failed to start within 30 seconds"
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

Write-Host "[OK] API is healthy" -ForegroundColor Green
Write-Host ""

# Start Cloudflare Quick Tunnel
Write-Host "Starting Cloudflare Quick Tunnel..." -ForegroundColor Cyan
Write-Host ""

$tunnelUrl = $null
$tunnelProcess = Start-Process -FilePath $CloudflaredPath -ArgumentList "tunnel", "--url", "http://127.0.0.1:$ApiPort" -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $env:TEMP "cloudflared_output.log") -RedirectStandardError (Join-Path $env:TEMP "cloudflared_error.log")

# Wait for tunnel URL
Write-Host "Waiting for tunnel URL..." -ForegroundColor Yellow
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 1
    $output = Get-Content (Join-Path $env:TEMP "cloudflared_output.log") -ErrorAction SilentlyContinue -Raw
    if ($output -match "https://[\w-]+\.trycloudflare\.com") {
        $tunnelUrl = $matches[0]
        break
    }
}

if (-not $tunnelUrl) {
    Write-Error "Failed to get tunnel URL. Check cloudflared logs:"
    Write-Host "  $env:TEMP\cloudflared_output.log" -ForegroundColor Gray
    Write-Host "  $env:TEMP\cloudflared_error.log" -ForegroundColor Gray
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $tunnelProcess.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

Write-Host "" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green
Write-Host "[OK] TUNNEL ACTIVE" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green
Write-Host ""
Write-Host "Public API URL: $tunnelUrl" -ForegroundColor Cyan
Write-Host ""
Write-Host "Endpoints:" -ForegroundColor Cyan
Write-Host "  Health:       $tunnelUrl/health" -ForegroundColor White
Write-Host "  NLU Understand: $tunnelUrl/api/v1/nlu/understand" -ForegroundColor White
Write-Host "  Render:       $tunnelUrl/api/v1/responses/render" -ForegroundColor White
Write-Host "  API Docs:     $tunnelUrl/docs" -ForegroundColor White
Write-Host ""

if ($ApiKey) {
    Write-Host "Authentication: Bearer Token required" -ForegroundColor Yellow
    Write-Host "Header: Authorization: Bearer YOUR_API_KEY" -ForegroundColor White
} else {
    Write-Host "[WARN] Authentication: DISABLED (no API_KEY set)" -ForegroundColor Yellow
    Write-Host "   Set API_KEY in .env or pass -ApiKey parameter" -ForegroundColor Gray
}

Write-Host ""
Write-Host "To stop: Press Ctrl+C" -ForegroundColor Gray
Write-Host ""

# Keep running and handle Ctrl+C
try {
    while ($true) {
        Start-Sleep -Seconds 10
        # Check if processes are still alive
        if (-not (Get-Process -Id $apiProcess.Id -ErrorAction SilentlyContinue)) {
            Write-Error "API process died!"
            break
        }
        if (-not (Get-Process -Id $tunnelProcess.Id -ErrorAction SilentlyContinue)) {
            Write-Error "Tunnel process died!"
            break
        }
    }
} catch {
    # Ctrl+C pressed
}
finally {
    Write-Host ""
    Write-Host "Shutting down..." -ForegroundColor Yellow
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $tunnelProcess.Id -Force -ErrorAction SilentlyContinue
    Write-Host "Stopped." -ForegroundColor Green
}
