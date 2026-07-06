@echo off
cd /d "%~dp0.."
call "%~dp0..\tools\hbase-2.5.13\bin\hbase.cmd" master start 1>"%~dp0..\tools\hbase-logs\hbase-master.out" 2>"%~dp0..\tools\hbase-logs\hbase-master.err"

