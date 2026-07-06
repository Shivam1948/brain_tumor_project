. "$PSScriptRoot\hbase-env.ps1"
$LogDir = Join-Path $ProjectRoot "tools\hbase-logs"
$PidFile = Join-Path $LogDir "hbase-master.pid"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$ExistingPid = if (Test-Path $PidFile) { Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1 } else { $null }
if ($ExistingPid -and (Get-Process -Id $ExistingPid -ErrorAction SilentlyContinue)) {
    Write-Host "HBase already appears to be running with PID $ExistingPid."
    exit 0
}

$StartInfo = [System.Diagnostics.ProcessStartInfo]::new()
$StartInfo.FileName = "$env:ComSpec"
$StartInfo.Arguments = "/c `"`"$PSScriptRoot\hbase-master-run.cmd`"`""
$StartInfo.WorkingDirectory = $ProjectRoot
$StartInfo.UseShellExecute = $false
$StartInfo.CreateNoWindow = $true

$Process = [System.Diagnostics.Process]::new()
$Process.StartInfo = $StartInfo
$null = $Process.Start()

Set-Content -Path $PidFile -Value $Process.Id
Write-Host "Started HBase master in standalone mode with PID $($Process.Id)."
Write-Host "Logs: $LogDir"
