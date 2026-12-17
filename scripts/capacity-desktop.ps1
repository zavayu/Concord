# Sample the two local workers. Run with other Concord workers stopped.
param([ValidateRange(1,8)][int]$Threads=1, [switch]$Repeat)
$CpuMiB=10240
$VulkanMiB=11776
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (Get-Process concord-worker -ErrorAction SilentlyContinue) { throw 'Another worker is already active' }
$used = (Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object DedicatedUsage -Maximum).Maximum
if (!$used -or 16384 - [Math]::Ceiling($used / 1MB) -lt $VulkanMiB) { throw 'Insufficient available testbed VRAM' }
if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB -lt ($CpuMiB + 2048) * 1MB) {
    throw 'Insufficient available system RAM for this trial'
}
if (!(Test-Path private/capacity/reference.bin)) { throw 'Run capacity-reference first' }
cargo build --locked --release -p concord-peer --example capacity
if ($LASTEXITCODE) { throw 'Build failed' }
$dir = New-Item -ItemType Directory -Force "private/capacity/$(Get-Date -Format yyyyMMdd-HHmmss)"
$oldRepeat = $env:CONCORD_CAPACITY_REPEAT
$oldThreads = $env:CONCORD_CAPACITY_CPU_THREADS
try {
    $env:CONCORD_CAPACITY_REPEAT = if ($Repeat) { "1" } else { $null }
    $env:CONCORD_CAPACITY_CPU_THREADS = "$Threads"
    Set-Content -LiteralPath "$dir/threads.txt" -Value $Threads
    $job = Start-Process target/release/examples/capacity.exe -ArgumentList "desktop $CpuMiB $VulkanMiB" -WindowStyle Hidden -PassThru -RedirectStandardOutput "$dir/run.jsonl" -RedirectStandardError "$dir/console.log"
} finally {
    $env:CONCORD_CAPACITY_CPU_THREADS = $oldThreads
    $env:CONCORD_CAPACITY_REPEAT = $oldRepeat
}
$null = $job.Handle
& "$PSScriptRoot/capacity-samples.ps1" -Owner $job.Id -OutputFile "$dir/samples.csv"
$job.WaitForExit()
Get-Content "$dir/console.log"
Get-Content "$dir/run.jsonl"
if ($job.ExitCode) { throw 'Capacity probe failed' }
