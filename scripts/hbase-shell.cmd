@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0hbase-shell.ps1" %*
