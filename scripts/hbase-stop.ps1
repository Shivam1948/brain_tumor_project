. "$PSScriptRoot\hbase-env.ps1"
$LogDir = Join-Path $ProjectRoot "tools\hbase-logs"
$PidFile = Join-Path $LogDir "hbase-master.pid"

& "$env:HBASE_HOME\bin\hbase.cmd" master stop

if (Test-Path $PidFile) {
    $Pid = Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    Start-Sleep -Seconds 5
    $Process = if ($Pid) { Get-Process -Id $Pid -ErrorAction SilentlyContinue } else { $null }
    if ($Process) {
        Stop-Process -Id $Pid -Force
    }
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}
