# Launch from a normal PowerShell window in either existing M4 checkout.
param(
    [ValidateSet('desktop','laptop')][string]$Role='laptop',
    [string]$Endpoint,
    [switch]$BuildOnly
)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'VS 2022 C++ tools required' }
$env:CONCORD_VCVARS = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if ($Role -eq 'laptop') {
    $gpu='m4-cuda'
    $env:CUDA_PATH=(Resolve-Path private/toolchains/cuda-12.9.1).Path
    $env:PATH="$env:CUDA_PATH\bin;$env:PATH"
    $env:CUDA_DISABLE_PTX_JIT='1'
} else {
    $gpu='m4'
    if (Test-Path private/m4/sdk) { $env:VULKAN_SDK=(Resolve-Path private/m4/sdk).Path }
}
foreach ($tree in 'm1',$gpu) {
    if (!(Test-Path "target/$tree/CMakeCache.txt")) { throw "Missing M4 checkpoint build target/$tree" }
    $env:CONCORD_TREE=$tree
    & cmd.exe /d /c 'call "%CONCORD_VCVARS%" >nul && cmake --build target/%CONCORD_TREE% --target concord-worker --parallel 4'
    if ($LASTEXITCODE) { throw "Worker rebuild failed for $tree" }
}
cargo build --locked --release -p concord-peer --example pair
if ($LASTEXITCODE) { throw 'Peer build failed' }
if ($BuildOnly) { return }
if (!$Endpoint -and $Role -eq 'desktop') {
    $ips=@(Get-NetIPConfiguration | Where-Object IPv4DefaultGateway | ForEach-Object { $_.IPv4Address.IPAddress })
    if ($ips.Count -ne 1) { throw 'Use -Endpoint with the desired private IPv4 address and TCP port' }
    $Endpoint="$($ips[0]):48174"
}
if (!$Endpoint) { $Endpoint=Read-Host 'Enter the desktop endpoint shown on the other screen, including the port' }
& target/release/examples/pair.exe $Role.ToLowerInvariant() $Endpoint.Trim()
if ($LASTEXITCODE) { throw 'Physical test did not complete. Check both consoles.' }
