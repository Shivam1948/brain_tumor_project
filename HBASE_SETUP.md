# Local Apache HBase Setup

Apache HBase 2.5.13 is installed in:

```text
tools\hbase-2.5.13
```

Runtime data is stored outside OneDrive in:

```text
C:\hbase-run
```

Useful commands from the project root:

```powershell
.\scripts\hbase-start.cmd
.\scripts\hbase-shell.cmd
.\scripts\hbase-stop.cmd
.\scripts\hbase-version.cmd
```

Master UI:

```text
http://localhost:16010/master-status
```

Logs:

```text
tools\hbase-logs\hbase-master.err
tools\hbase-logs\hbase-master.out
```

