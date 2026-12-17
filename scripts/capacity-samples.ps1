# Restrict counters to workers launched by this benchmark.
param([int]$Owner,[string]$OutputFile)
$ErrorActionPreference='Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
while (Get-Process -Id $Owner -ErrorAction SilentlyContinue) {
    if (!(Get-Process concord-worker -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 1
        continue
    }
    $workers = @(Get-CimInstance Win32_Process -Filter "Name='concord-worker.exe' AND ParentProcessId=$Owner")
    $gpu = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory)
    foreach ($w in $workers) {
        $usage = @($gpu | Where-Object { $_.Name -like "pid_$($w.ProcessId)_*" })
        [pscustomobject]@{
            ms=$clock.ElapsedMilliseconds
            role=if ($w.ExecutablePath -like '*\m4\*') {'vulkan'} elseif ($w.ExecutablePath -like '*\m1\*') {'cpu'} elseif ($w.ExecutablePath -like '*\m4-cuda\*') {'cuda'} else {'unknown'}
            working_set=$w.WorkingSetSize
            peak_working_set=$w.PeakWorkingSetSize * 1KB
            faults=$w.PageFaults
            reads=$w.ReadTransferCount
            dedicated=($usage | Measure-Object DedicatedUsage -Sum).Sum
            shared=($usage | Measure-Object SharedUsage -Sum).Sum
        } | Export-Csv $OutputFile -Append -NoTypeInformation
    }
    Start-Sleep -Milliseconds 500
}
