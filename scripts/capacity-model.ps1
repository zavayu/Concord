# Opt-in, resumable download for the GPU capacity test.
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$m = Get-Content fixtures/m4-capacity.json -Raw | ConvertFrom-Json
$dest = 'models/qwen32.gguf'
New-Item -ItemType Directory -Force models | Out-Null
$source = $dest
if (!(Test-Path -LiteralPath $dest)) {
    $source = "$dest.part"
    if (!(Test-Path -LiteralPath $source) -or (Get-Item -LiteralPath $source).Length -lt $m.bytes) {
        $url = "https://huggingface.co/$($m.repository)/resolve/$($m.revision)/$($m.artifact)"
        curl.exe --fail --location --proto '=https' --retry 3 --continue-at - --output $source $url
        if ($LASTEXITCODE) { throw 'Download interrupted. Run again to resume.' }
    }
}
if ((Get-Item -LiteralPath $source).Length -ne $m.bytes -or (Get-FileHash -LiteralPath $source).Hash -ne $m.sha256) {
    throw 'Unexpected capacity artifact. Check the local file before retrying.'
}
if ($source -ne $dest) { Rename-Item -LiteralPath $source -NewName 'qwen32.gguf' }
Write-Host 'Verified Qwen2.5 32B Q4_K_M'
