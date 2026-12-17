# Download a pinned, local CUDA toolchain. Does not install or update a driver.
param([string]$Destination = 'private/toolchains/cuda-12.9.1')
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$manifest = Get-Content (Join-Path $repo 'fixtures/cuda-toolkit.json') -Raw | ConvertFrom-Json
$target = if ([IO.Path]::IsPathRooted($Destination)) {
    [IO.Path]::GetFullPath($Destination)
} else {
    [IO.Path]::GetFullPath((Join-Path $repo $Destination))
}
New-Item -ItemType Directory -Force $target | Out-Null
foreach ($component in $manifest.components.PSObject.Properties) {
    $name = $component.Name
    $spec = $component.Value
    $download = Join-Path $target "archives/$name.zip"
    New-Item -ItemType Directory -Force (Split-Path $download) | Out-Null
    if (!(Test-Path -LiteralPath $download)) {
        & curl.exe --proto '=https' --proto-redir '=https' -fsSL --retry 3 -o $download $spec.url
        if ($LASTEXITCODE) { throw "Download failed: $name" }
    }
    if ((Get-Item -LiteralPath $download).Length -ne $spec.bytes -or
        (Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash.ToLower() -ne $spec.sha256) {
        throw "Size or SHA-256 mismatch: $name"
    }
    $unpack = Join-Path $target "archives/$name"
    Expand-Archive -LiteralPath $download -DestinationPath $unpack -Force
    $source = @(Get-ChildItem -LiteralPath $unpack -Directory)
    if ($source.Count -ne 1) { throw "Unexpected archive layout: $name" }
    foreach ($entry in Get-ChildItem -LiteralPath $source[0].FullName) {
        if ($entry.PSIsContainer) {
            Copy-Item -LiteralPath $entry.FullName -Destination $target -Recurse -Force
        } else {
            $license = Join-Path $target "licenses/$name"
            New-Item -ItemType Directory -Force $license | Out-Null
            Copy-Item -LiteralPath $entry.FullName -Destination $license -Force
        }
    }
    Write-Output "Verified $name $($spec.version)"
}
Write-Output "CUDA toolchain: $target"
