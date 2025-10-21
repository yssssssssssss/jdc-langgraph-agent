# PowerShell script to start both backend and frontend servers with real-time logs

# Get the script directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition

Write-Host "🚀 Starting both backend and frontend servers with real-time logs..."
Write-Host "📝 You will see all backend and frontend output in real-time"
Write-Host "🔗 Frontend: http://localhost:3100"
Write-Host "🔗 Backend API: http://localhost:8100"
Write-Host "⏹️  Press Ctrl+C to stop both servers"
Write-Host ""

# Change to frontend directory and run concurrently
Set-Location "$scriptDir\frontend"
npm run dev:all