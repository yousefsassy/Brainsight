<#
.SYNOPSIS
Start a training queue as a hidden background process that keeps running after Claude, the
terminal or the user session's shells are closed (stop it with runs\queue\STOP or STOP_NOW).

.EXAMPLE
powershell -ExecutionPolicy Bypass -File scripts\launch_queue.ps1 configs\queue\m5_main.toml
#>
param(
    [Parameter(Mandatory = $true)] [string] $Queue,
    [switch] $RetryFailed
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$qdir = Join-Path $root "runs\queue"
New-Item -ItemType Directory -Force $qdir | Out-Null
$name = [IO.Path]::GetFileNameWithoutExtension($Queue)
$out = Join-Path $qdir "$name.stdout.log"
$retry = if ($RetryFailed) { " --retry-failed" } else { "" }
# Win32_Process.Create: the WMI service creates the process, so it is outside this shell's process
# tree and job object and is not killed when the caller exits. A second queue refuses to start.
$cmd = "cmd.exe /d /s /c `"`"$python`" -m brainsight.training queue `"$Queue`"$retry >> `"$out`" 2>&1`""
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmd; CurrentDirectory = $root; ProcessStartupInformation = $startup
}
if ($result.ReturnValue -ne 0) { throw "Win32_Process.Create failed with code $($result.ReturnValue)" }
"launched (cmd.exe pid $($result.ProcessId)); output: $out"
"status:  .venv\Scripts\python.exe -m brainsight.training status"
