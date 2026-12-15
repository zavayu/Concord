$ErrorActionPreference = 'Stop'
function Get-VerifiedAsset($Url, $File, $Hash) {
    if (!(Test-Path -LiteralPath $File)) {
        curl.exe -fL --retry 3 $Url -o "$File.part"
        if ($LASTEXITCODE) { throw "Download failed for $File" }
        if ((Get-FileHash "$File.part").Hash -ne $Hash) { throw "Checksum failed for $File.part" }
        Move-Item -LiteralPath "$File.part" -Destination $File
    }
    if ((Get-FileHash $File).Hash -ne $Hash) { throw "Checksum failed for $File" }
}
Get-VerifiedAsset 'https://github.com/ggml-org/llama.cpp/releases/download/b13358/llama-b13358-bin-win-vulkan-x64.zip' vk.zip '08af870f7cb0737cbf145788b9729a9685e4712ef1579928b710ee9ca75af2b8'
Get-VerifiedAsset 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf' model.gguf '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
New-Item -ItemType Directory -Force runtime | Out-Null
tar.exe -xf vk.zip -C runtime
if ($LASTEXITCODE) { throw 'Extraction failed' }
if (!(Test-Path .venv/Scripts/python.exe)) { py -3.14 -m venv .venv }
.venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Install failed' }
