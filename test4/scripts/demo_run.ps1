# PowerShell demo runner: starts uvicorn, simple static server, and generator
Write-Host "Starting demo..."
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process -NoNewWindow -FilePath python -ArgumentList -m,uvicorn,inference.server:app,--host,127.0.0.1,--port,8000
Start-Sleep -Seconds 1
Push-Location "$root\..\demo\frontend"
Start-Process -NoNewWindow -FilePath python -ArgumentList -m,http.server,3000
Pop-Location
Start-Process -NoNewWindow -FilePath python -ArgumentList data/synth_gen.py,--stream,http://127.0.0.1:8000/infer,--rate,8
Write-Host "Dashboard: http://localhost:3000"
