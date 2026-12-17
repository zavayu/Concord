# Offline only. No listener, pairing, download or calibration.
param([ValidateSet('desktop','laptop')][string]$Role='laptop', [switch]$Sweep)
$ErrorActionPreference='Stop'
Set-Location (Join-Path $PSScriptRoot '..')
if (!(Test-Path models/qwen32.gguf)) { throw 'Missing local capacity model' }
if (Get-ChildItem Env: | Where-Object Name -Like 'GGML_VK_DISABLE_*') { throw 'Remove Vulkan diagnostic overrides first' }
& "$PSScriptRoot/capacity-model.ps1"
if ($Role -eq 'desktop') {
    $backend='Vulkan'
    $blocks=27
    if ((Get-FileHash private/capacity/reference.bin).Hash -ne '4CFD9F544F627633FE6D5CC73F7D2577E57824F2BC37351715BEBE98E0933E10') { throw 'Unexpected desktop oracle' }
} else {
    if ($Sweep) { throw 'Sweep needs the desktop Vulkan backend' }
    $backend='CUDA'
    $blocks=6
    $free=@(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if ($LASTEXITCODE -or $free.Count -ne 1 -or [int]$free[0] -lt 3584) { throw 'Need one NVIDIA GPU with 3584 MiB free' }
}
& "$PSScriptRoot/physical.ps1" -Role $Role -BuildOnly
& cmd.exe /d /c 'call "%CONCORD_VCVARS%" >nul && "%CONCORD_CMAKE%" --build target/%CONCORD_TREE% --target concord-ranges --parallel 4'
if ($LASTEXITCODE) { throw 'Diagnostic build failed' }
$exe="target/$env:CONCORD_TREE/concord-ranges.exe"
$env:CONCORD_CAPACITY_CPU_THREADS='8'
New-Item -ItemType Directory -Force private/capacity | Out-Null
function Invoke-DriftProbe([string]$Name,[string[]]$Arguments) {
    Write-Host "Running $Name locally..."
    $raw=& $exe @Arguments
    if ($LASTEXITCODE) { throw "Failed $Name" }
    $data=$raw | ConvertFrom-Json
    $raw | Set-Content -Encoding ascii "private/capacity/$Name.json"
    return $data
}
$d=Invoke-DriftProbe "trace-$backend" @('drift',$backend,$blocks)
if ($d.cpu_probe_effect.max_abs -ne 0 -or $d.gpu_probe_effect.max_abs -ne 0) { throw 'Instrumentation changed output. Keep the local trace for review.' }
$m=Invoke-DriftProbe "middle-$backend" @('middle-drift',$backend)
Write-Host "$backend diagnostics, maximum absolute differences"
Write-Host "Block 5 cumulative $($d.signals.'l_out-5'.max_abs) isolated $($d.block5_same_input.max_abs)"
foreach ($p in @($d.replay.PSObject.Properties) + @($m.ffn.'23'.replay.PSObject.Properties) + @($m.ffn.'26'.replay.PSObject.Properties)) {
    $v=$p.Value
    Write-Host "$($p.Name) CPU-GPU $($v.cpu_vs_gpu.max_abs) vs double (CPU, GPU, GPU F32 request, single) $($v.fp64_vs_cpu.max_abs) $($v.fp64_vs_gpu.max_abs) $($v.fp64_vs_gpu_f32acc.max_abs) $($v.fp64_vs_gpu_single.max_abs)"
    if ($p.Name -like '*ffn_down*' -or $p.Name -eq 'blk.5.ffn_up.weight') {
        Write-Host "  row $($v.row) channel $($v.channel) CPU / GPU same / GPU own / F32 / double $($v.channel_cpu) $($v.channel_gpu) $($v.channel_gpu_own_input) $($v.channel_gpu_f32acc) $($v.channel_reference)"
    }
}
Write-Host 'Block | isolated prefill, decode | through cut 27 prefill, decode, relative'
foreach ($i in 19..26) {
    $k=[string]$i
    $x=$m.isolated.$k
    $y=$m.tails.$k
    Write-Host "$i $($x.prefill) $($x.decode) $($y.prefill) $($y.decode) $($y.relative)"
}

if ($Sweep) {
    foreach ($mode in 'F16','COOPMAT','INTEGER_DOT_PRODUCT','FUSION','MMVQ') {
        $key="GGML_VK_DISABLE_$mode"
        try {
            [Environment]::SetEnvironmentVariable($key,'1','Process')
            $null=Invoke-DriftProbe "trace-$mode" @('drift','Vulkan',6)
        } finally {
            [Environment]::SetEnvironmentVariable($key,$null,'Process')
        }
    }
}
