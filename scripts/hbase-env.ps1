$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:JAVA_HOME = "C:\Program Files\Java\jdk1.8.0_481"
$env:HADOOP_HOME = "C:\hadoop"
$env:HBASE_HOME = Join-Path $ProjectRoot "tools\hbase-2.5.13"
$env:HBASE_CONF_DIR = Join-Path $env:HBASE_HOME "conf"
$env:Path = "$($env:HBASE_HOME)\bin;$($env:JAVA_HOME)\bin;$($env:HADOOP_HOME)\bin;$env:Path"
