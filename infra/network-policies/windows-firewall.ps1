<#
.SYNOPSIS
  Second layer of zero egress: Windows Firewall rules that block all outbound
  traffic from the programs the KYC server runs.

.DESCRIPTION
  The app already blocks its own network access in code (backend/app/core/egress_guard.py),
  but that can't stop native code (inside OpenCV, Tesseract) or child processes.
  These rules block outbound traffic at the operating-system level.

  Loopback (127.0.0.1) is never filtered by Windows Firewall, so the capture page
  at http://127.0.0.1:8000/ keeps working.

  IMPORTANT: a rule on python.exe blocks EVERY program run with that Python,
  including pip. Use a separate Python installation just for the server, and point
  -PythonPath at it.

  Install and Remove need an administrator PowerShell. Status and -DryRun don't.

.EXAMPLE
  .\windows-firewall.ps1 -Action Install -DryRun          # show the rules, change nothing
  .\windows-firewall.ps1 -Action Install                  # add the rules (admin)
  .\windows-firewall.ps1 -Action Status
  .\windows-firewall.ps1 -Action Remove                   # delete the rules (admin)
#>
[CmdletBinding()]
param(
    [ValidateSet("Install", "Remove", "Status")]
    [string]$Action = "Status",
    # Python that runs the server. Default: the real interpreter behind "python" on PATH.
    [string]$PythonPath,
    # Tesseract binary. Default: C:\Program Files\Tesseract-OCR\tesseract.exe if present.
    [string]$TesseractPath,
    # Print what would be done without changing anything.
    [switch]$DryRun,
    # Skip the confirmation question.
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$Group = "Zero-Egress KYC"

function Test-Admin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    return ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Resolve-PythonPath {
    if ($PythonPath) { return (Resolve-Path $PythonPath).Path }
    # A venv's python.exe only launches the base interpreter, which is the process
    # that actually opens connections, so the rule must target the base one.
    $base = & python -c "import sys; print(getattr(sys, '_base_executable', sys.executable))"
    if (-not $base) { throw "Could not find Python. Pass -PythonPath." }
    return $base.Trim()
}

function Resolve-TesseractPath {
    if ($TesseractPath) { return (Resolve-Path $TesseractPath).Path }
    $default = "C:\Program Files\Tesseract-OCR\tesseract.exe"
    if (Test-Path $default) { return $default }
    $found = Get-Command tesseract -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    return $null
}

function Get-Targets {
    $targets = @([pscustomobject]@{ Name = "python"; Path = Resolve-PythonPath })
    $tess = Resolve-TesseractPath
    if ($tess) { $targets += [pscustomobject]@{ Name = "tesseract"; Path = $tess } }
    return $targets
}

function Show-Status {
    $rules = Get-NetFirewallRule -Group $Group -ErrorAction SilentlyContinue
    if (-not $rules) {
        Write-Host "No Zero-Egress KYC firewall rules are installed."
        return
    }
    foreach ($rule in $rules) {
        $program = ($rule | Get-NetFirewallApplicationFilter).Program
        $state = if ($rule.Enabled -eq "True") { "enabled" } else { "DISABLED" }
        Write-Host ("{0,-9} {1} {2}  ->  {3}" -f $state, $rule.Direction, $rule.Action, $program)
    }
}

switch ($Action) {
    "Status" {
        Show-Status
    }

    "Install" {
        $targets = Get-Targets
        Write-Host "Outbound traffic will be blocked for:"
        $targets | ForEach-Object { Write-Host ("  {0,-10} {1}" -f $_.Name, $_.Path) }
        Write-Host ""
        Write-Host "Loopback (127.0.0.1) is not affected: the capture page keeps working."
        Write-Host "Every program run with this Python loses network access too, including pip."

        if ($DryRun) {
            Write-Host ""
            Write-Host "Dry run. These commands would be run:"
            foreach ($t in $targets) {
                Write-Host ("  New-NetFirewallRule -DisplayName 'Zero-Egress KYC: block outbound ({0})' -Group '{1}' -Direction Outbound -Action Block -Program '{2}' -Profile Any" -f $t.Name, $Group, $t.Path)
            }
            return
        }
        if (-not (Test-Admin)) { throw "Installing firewall rules needs an administrator PowerShell." }
        if (-not $Force) {
            $answer = Read-Host "Type YES to add these rules"
            if ($answer -cne "YES") { Write-Host "Nothing changed."; return }
        }

        # Replace any earlier rules so paths stay current.
        Get-NetFirewallRule -Group $Group -ErrorAction SilentlyContinue | Remove-NetFirewallRule
        foreach ($t in $targets) {
            New-NetFirewallRule -DisplayName "Zero-Egress KYC: block outbound ($($t.Name))" `
                -Group $Group -Direction Outbound -Action Block -Program $t.Path `
                -Profile Any -Enabled True | Out-Null
        }
        Write-Host "Rules added. Check they work with:  python infra\network-policies\verify_egress_block.py"
        Show-Status
    }

    "Remove" {
        $rules = Get-NetFirewallRule -Group $Group -ErrorAction SilentlyContinue
        if (-not $rules) { Write-Host "No Zero-Egress KYC firewall rules to remove."; return }
        if ($DryRun) { Write-Host "Dry run: would remove $(@($rules).Count) rule(s)."; return }
        if (-not (Test-Admin)) { throw "Removing firewall rules needs an administrator PowerShell." }
        $rules | Remove-NetFirewallRule
        Write-Host "Removed $(@($rules).Count) rule(s). Outbound traffic is no longer blocked by the firewall."
    }
}
