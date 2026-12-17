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
