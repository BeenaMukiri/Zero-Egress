# Network policies: the second layer of zero egress

The app blocks its own network access in code (`backend/app/core/egress_guard.py`). That catches mistakes early, but it can't stop native code inside libraries (OpenCV, Tesseract) or programs the app starts. The rules here block outbound traffic at the operating-system level, so anything the guard misses is still stopped.

| Layer | Blocks | Can't block |
|---|---|---|
| In-process guard | Python sockets and DNS lookups made from Python | Native code, child processes |
| Firewall (this folder) | All outbound traffic from the server's programs, whatever opened it | DNS lookups on Windows (made by the system DNS service, see below) |

Both leave loopback (`127.0.0.1`) open, so the capture page and API keep working.

## Windows

```powershell
.\infra\network-policies\windows-firewall.ps1 -Action Install -DryRun
```

Shows exactly which rules would be added, changing nothing. Then, in an **administrator** PowerShell:

```powershell
.\infra\network-policies\windows-firewall.ps1 -Action Install
```

It asks you to type `YES` before changing anything. Check that it works, using the same Python as the server:

```powershell
python infra\network-policies\verify_egress_block.py
```

The check never contacts the internet: it tries your own router on the local network and expects Windows to refuse the connection with error 10013. Exit code 0 means blocked.

```powershell
.\infra\network-policies\windows-firewall.ps1 -Action Status
```

```powershell
.\infra\network-policies\windows-firewall.ps1 -Action Remove
```

**Side effect:** the rule targets `python.exe` itself, so every program run with that Python loses network access, including `pip`. Install packages first, or better, give the server its own Python installation and pass it with `-PythonPath`. A venv doesn't help: its `python.exe` only launches the main interpreter, which is the process the rule has to target.

**DNS:** Windows resolves host names in a system service (Dnscache), not in `python.exe`, so this rule can't stop a lookup such as `secret-data.example.com`, a slow covert channel. The in-process guard blocks lookups made from Python; native code could still trigger one. Closing that fully needs a DNS policy on the machine or network, outside this project.

## Linux

`linux-nftables.conf` drops everything sent by a dedicated `kyc` user except on loopback, covering every process the server runs, without affecting other programs. Instructions are at the top of the file. It hasn't been tested on a Linux machine yet.
