# Launch from a normal PowerShell window in either existing M4 checkout.
param(
    [ValidateSet('desktop','laptop')][string]$Role='laptop',
    [string]$Endpoint,
    [switch]$Capacity,
    [switch]$Hybrid,
    [switch]$Competition,
    [switch]$Recheck,
    [switch]$Service,
    [switch]$Sdk,
    [switch]$BuildOnly
)
$ErrorActionPreference='Stop'
if ($Sdk) { $Service = $true }
if ($Hybrid) { $Capacity = $true }
if (($Competition -and $Capacity) -or ($Recheck -and ($Competition -or $Capacity))) { throw "Choose one trial mode" }
Set-Location (Join-Path $PSScriptRoot '..')
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'VS 2022 C++ tools required' }
$env:CONCORD_VCVARS = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
if ($cmake) {
    $env:CONCORD_CMAKE = $cmake.Source
} else {
    $env:CONCORD_CMAKE = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    if (!(Test-Path -LiteralPath $env:CONCORD_CMAKE -PathType Leaf)) { throw 'CMake not found. Add cmake.exe to PATH or install the Visual Studio CMake tools.' }
}
if ($Role -eq 'laptop') {
    $gpu='m4-cuda'
    $cache = 'target/m4-cuda/CMakeCache.txt'
    if (!(Test-Path -LiteralPath $cache -PathType Leaf)) { throw 'Missing target/m4-cuda/CMakeCache.txt. Configure the laptop CUDA build using docs/m4-laptop.md.' }
    $entry = Select-String -LiteralPath $cache -Pattern '^CMAKE_CUDA_COMPILER:[^=]+=(?<compiler>.+)$' | Select-Object -First 1
    if (!$entry) { throw 'No CUDA compiler recorded in target/m4-cuda/CMakeCache.txt. Reconfigure the CUDA build using docs/m4-laptop.md.' }
    $compiler = $entry.Matches[0].Groups['compiler'].Value
    if (!(Test-Path -LiteralPath $compiler -PathType Leaf)) { throw "CUDA compiler recorded in $cache is missing: $compiler. Restore that toolkit or reconfigure the CUDA build using docs/m4-laptop.md." }
    $env:CUDA_PATH = (Get-Item -LiteralPath $compiler).Directory.Parent.FullName
    $env:PATH="$env:CUDA_PATH\bin;$env:PATH"
    $env:CUDA_DISABLE_PTX_JIT='1'
} else {
    $gpu='m4'
    if (Test-Path private/m4/sdk) { $env:VULKAN_SDK=(Resolve-Path private/m4/sdk).Path }
}
foreach ($tree in 'm1',$gpu) {
    if (!(Test-Path "target/$tree/CMakeCache.txt")) { throw "Missing M4 checkpoint build target/$tree" }
    $env:CONCORD_TREE=$tree
    & cmd.exe /d /c 'call "%CONCORD_VCVARS%" >nul && "%CONCORD_CMAKE%" --build target/%CONCORD_TREE% --target concord-worker --parallel 4'
    if ($LASTEXITCODE) { throw "Worker rebuild failed for $tree" }
}
if ($Service) {
    cargo build --locked --release -p concord
    if ($LASTEXITCODE) { throw 'Service build failed' }
    if ($BuildOnly) { return }
    if ($Role -eq 'desktop') {
        if (!$Endpoint) {
            $ips=@(Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { $_.IPv4Address.IPAddress })
            if ($ips.Count -ne 1) { throw 'Use -Endpoint with the desired private IPv4 address' }
            $Endpoint=$ips[0]
        }
        $env:CONCORD_TRIAL_IP=$Endpoint
    }
    if ($Sdk) {
        $sdkPython = 'private/m7-sdk/Scripts/python.exe'
        if (!(Test-Path -LiteralPath $sdkPython)) {
            & python -m venv private/m7-sdk
            if ($LASTEXITCODE) { throw 'Unable to create SDK environment' }
        }
        & $sdkPython -m pip install --only-binary=:all: --disable-pip-version-check --quiet openai==3.73.0
        if ($LASTEXITCODE) { throw 'SDK installation failed' }
        & $sdkPython -u scripts/m7_pair.py $Role.ToLowerInvariant() --sdk
    } else {
        & python -u scripts/m7_pair.py $Role.ToLowerInvariant()
    }
    if ($LASTEXITCODE) { throw 'M7 service check stopped. Check both consoles.' }
    return
}
cargo build --locked --release -p concord-peer --example pair
if ($LASTEXITCODE) { throw 'Peer build failed' }
if ($BuildOnly) { return }
if ($Capacity -and !(Test-Path models/qwen32.gguf)) {
    Write-Host 'Fetching the pinned 19.85 GB model into the local models directory.'
    & "$PSScriptRoot/capacity-model.ps1"
}
if (!$Endpoint -and $Role -eq 'desktop') {
    $ips=@(Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { $_.IPv4Address.IPAddress })
    if ($ips.Count -ne 1) { throw 'Use -Endpoint with the desired private IPv4 address and TCP port' }
    $Endpoint="$($ips[0]):48174"
}
if (!$Endpoint) { $Endpoint=Read-Host 'Enter the desktop endpoint shown on the other screen, including the port' }
if ($Capacity) {
    if (!(Test-Path models/qwen32.gguf)) { throw 'Run scripts/capacity-model.ps1 first' }
    if ($Role -eq 'desktop' -and !(Test-Path private/capacity/reference.bin)) { throw 'Missing full-graph capacity reference' }
    $minFree = if ($Role -eq 'desktop') { 13200 } else { 7328 }
    $mode = 'capacity'
    if ($Sdk) { $Service = $true }
if ($Hybrid) {
        $mode = 'hybrid'
        $minFree = if ($Role -eq 'desktop') { 11776 } else { 3072 }
        $minRam = if ($Role -eq 'desktop') { 10240 } else { 3072 }
        if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1KB -lt $minRam * 1MB) {
            throw "This trial needs $minRam MiB available system RAM."
        }
    }
    if ($Role -eq 'desktop') {
        $used = (Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | Measure-Object DedicatedUsage -Maximum).Maximum
        if (!$used) { throw 'GPU counters unavailable' }
        $free = 16384 - [Math]::Ceiling($used / 1MB)
    } else {
        $available = @(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
        if ($LASTEXITCODE -or $available.Count -ne 1) { throw 'Expected one NVIDIA GPU' }
        $free = [int]$available[0]
    }
    if ($free -lt $minFree) { throw "Only $free MiB VRAM available. Close GPU workloads and retry with at least $minFree MiB." }
    Write-Host "Capacity trial on the M4 testbed. Approximately $free MiB free before load."
    $dir = New-Item -ItemType Directory -Force "private/capacity/$(Get-Date -Format yyyyMMdd-HHmmss)"
    $helper = Start-Process target/release/examples/pair.exe -ArgumentList @($Role.ToLowerInvariant(), $Endpoint.Trim(), $mode) -NoNewWindow -PassThru
    $null = $helper.Handle
    & "$PSScriptRoot/capacity-samples.ps1" -Owner $helper.Id -OutputFile "$dir/samples.csv"
    $helper.WaitForExit()
    if ($helper.ExitCode) { throw 'Capacity trial stopped. Check both consoles and the role reports in private/capacity.' }
    return
} elseif ($Recheck) {
    $kind = 'physical'
    $address = [System.Net.IPAddress]::Parse(($Endpoint.Trim() -replace ':\d+$','').Trim('[',']'))
    if ([System.Net.IPAddress]::IsLoopback($address)) { $kind = 'loopback' }
    $report = "private/cross/m6-$($Role.ToLowerInvariant())-$kind-recheck.jsonl"
    if (Test-Path -LiteralPath $report) {
        $backup = "$report.$(Get-Date -Format yyyyMMdd-HHmmss-fff).bak"
        [System.IO.File]::Copy((Resolve-Path -LiteralPath $report).Path, (Join-Path (Get-Location).Path $backup))
    }
    & target/release/examples/pair.exe $Role.ToLowerInvariant() $Endpoint.Trim() recheck
} elseif ($Competition) {
    & target/release/examples/pair.exe $Role.ToLowerInvariant() $Endpoint.Trim() competition
} else {
    & target/release/examples/pair.exe $Role.ToLowerInvariant() $Endpoint.Trim()
}
if ($LASTEXITCODE) { throw 'Physical test did not complete. Check both consoles.' }

if ($Recheck -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python benchmarks/m6/competition.py $report
    if ($LASTEXITCODE) { throw "Recheck finished but report validation failed. Inspect $report." }
}
