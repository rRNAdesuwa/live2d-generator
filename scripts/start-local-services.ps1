# Windows-only service bootstrap. Never downloads models, enqueues work or stops a process.
[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [switch]$VerifyModels,
    [ValidateSet('All', 'Comfy', 'Vision')][string]$Service = 'All',
    [string]$ComfyPython,
    [string]$ComfySource,
    [ValidateRange(1, 55)][int]$WaitSeconds = 45
)
$ErrorActionPreference = 'Stop'
$Root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$Local = Join-Path $Root '.local'
$ModelRoot = Join-Path $Root 'models'
$RunDir = Join-Path $Local 'comfy-runtime'
$Llama = Join-Path $Root 'vendor\llama.cpp\b12015\llama-server.exe'
$VisionDir = Join-Path $ModelRoot 'vision\Qwen3-VL-2B-Instruct-GGUF'
$VisionModel = Join-Path $VisionDir 'Qwen3VL-2B-Instruct-Q4_K_M.gguf'
$VisionProjector = Join-Path $VisionDir 'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf'
$Metadata = Join-Path $Local 'local-inference-environment.json'
if (Test-Path -LiteralPath $Metadata) {
    $Known = Get-Content -LiteralPath $Metadata -Raw | ConvertFrom-Json
    if (-not $ComfyPython) { $ComfyPython = $Known.python }
    if (-not $ComfySource) { $ComfySource = $Known.source_directory }
}
$ComfyVramHeadroomGb = 4
$ComfyThreadLimit = 4
$ComfyPriorityClass = 'BelowNormal'
$ComfyThreadEnvNames = @('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')

function Read-LocalJson([string]$Url) {
    # All callers use the two fixed loopback endpoints below. No credentials or redirects.
    Invoke-RestMethod -Uri $Url -Method Get -TimeoutSec 3 -MaximumRedirection 0
}
function Get-Listeners([int]$Port) {
    @(Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}
function Get-ProcessPriorityClass([int]$TargetPid) {
    try {
        $Process = Get-Process -Id $TargetPid -ErrorAction Stop
        return $Process.PriorityClass.ToString()
    } catch {
        return $null
    }
}
function Same-Path([string]$A, [string]$B) {
    if (-not $A -or -not $B) { return $false }
    [IO.Path]::GetFullPath($A).TrimEnd('\', '/') -ieq [IO.Path]::GetFullPath($B).TrimEnd('\', '/')
}
function Has-Option($Argv, [string]$Flag, [string]$Expected, [switch]$IsPath) {
    $Items = @($Argv)
    for ($i = 0; $i -lt $Items.Count - 1; $i++) {
        if ($Items[$i] -eq $Flag) {
            if ($IsPath) { return (Same-Path $Items[$i + 1] $Expected) }
            return $Items[$i + 1] -eq $Expected
        }
    }
    return $false
}
function Get-OptionValue($Argv, [string]$Flag) {
    $Items = @($Argv)
    for ($i = 0; $i -lt $Items.Count - 1; $i++) {
        if ($Items[$i] -eq $Flag) { return $Items[$i + 1] }
    }
    return $null
}
function Test-ComfyVramHeadroomSupport {
    if (-not $ComfySource) { return $false }
    $Cli = Join-Path ([IO.Path]::GetFullPath($ComfySource)) 'comfy\cli_args.py'
    if (-not (Test-Path -LiteralPath $Cli -PathType Leaf)) { return $false }
    return (Get-Content -LiteralPath $Cli -Raw).Contains('--vram-headroom')
}
function Test-DynamicVramDefault($Argv) {
    $Items = @($Argv)
    foreach ($Disabled in @('--disable-dynamic-vram', '--highvram', '--gpu-only', '--novram', '--cpu')) {
        if ($Items -contains $Disabled) { return $false }
    }
    return $true
}
function Get-ComfyLaunchArguments {
    if (-not $ComfyPython -or -not $ComfySource) { return $null }
    $Executable = [IO.Path]::GetFullPath($ComfyPython)
    $SourceRoot = [IO.Path]::GetFullPath($ComfySource)
    $Main = Join-Path $SourceRoot 'main.py'
    $LaunchArgs = @('-B', $Main, '--base-directory', $RunDir, '--models-directory', $ModelRoot)
    foreach ($NamePart in @('input', 'output', 'temp', 'user', 'previews')) {
        $LaunchArgs += @("--$NamePart-directory", (Join-Path $RunDir $NamePart))
    }
    $LaunchArgs += @('--listen', '127.0.0.1', '--port', '47844', '--disable-all-custom-nodes', '--disable-auto-launch', '--disable-assets', '--offline', '--log-stdout')
    $HeadroomSupported = Test-ComfyVramHeadroomSupport
    $DynamicVramDefault = Test-DynamicVramDefault $LaunchArgs
    $HeadroomRequested = $HeadroomSupported -and $DynamicVramDefault
    if ($HeadroomRequested) { $LaunchArgs += @('--vram-headroom', [string]$ComfyVramHeadroomGb) }
    return [pscustomobject]@{
        executable = $Executable
        main = $Main
        arguments = @($LaunchArgs)
        headroomSupported = $HeadroomSupported
        dynamicVramDefault = $DynamicVramDefault
        headroomRequested = $HeadroomRequested
    }
}
function Get-ComfyRestartInstruction([int]$ListenerPid, $ResourcePolicy) {
    $Instruction = [ordered]@{
        available = $false
        service = 'Comfy'
        port = 47844
        pid = $ListenerPid
        idleAtCheck = $null
        command = $null
        reason = $null
        note = 'Instruction only; this check never stops a process. Run it manually only after confirming this exact project-owned listener is idle.'
    }
    if (-not $ResourcePolicy -or $ResourcePolicy.restartRequiredForConservative -ne $true) {
        $Instruction.reason = 'headroom-policy-already-effective-or-not-required'
        return [pscustomobject]$Instruction
    }
    try {
        $Queue = Read-LocalJson 'http://127.0.0.1:47844/queue'
        $Running = @($Queue.queue_running).Count
        $Pending = @($Queue.queue_pending).Count
        $Instruction.idleAtCheck = ($Running -eq 0 -and $Pending -eq 0)
        $Instruction.queue = [ordered]@{ running = $Running; pending = $Pending }
        if (-not $Instruction.idleAtCheck) { $Instruction.reason = 'queue-not-idle'; return [pscustomobject]$Instruction }
    } catch {
        $Instruction.reason = 'queue-not-readable'
        return [pscustomobject]$Instruction
    }
    $ScriptPath = Join-Path $PSScriptRoot 'start-local-services.ps1'
    $Instruction.available = $true
    $Instruction.command = 'Stop-Process -Id {0} -ErrorAction Stop; Start-Sleep -Milliseconds 750; pwsh -NoProfile -File "{1}" -Service Comfy' -f $ListenerPid, $ScriptPath
    [pscustomobject]$Instruction
}
function Service-Health([string]$Name) {
    $Port = if ($Name -eq 'Comfy') { 47844 } else { 47845 }
    $Url = "http://127.0.0.1:$Port"
    $Result = [ordered]@{ name = $Name; url = $Url; healthy = $false; owned = $false; listenerPid = $null; reason = $null }
    $Listeners = @(Get-Listeners $Port)
    if (-not $Listeners.Count) { $Result.reason = 'not-listening'; return [pscustomobject]$Result }
    if (@($Listeners | Where-Object { $_.LocalAddress -ne '127.0.0.1' }).Count) {
        $Result.reason = 'port-has-non-loopback-listener'; return [pscustomobject]$Result
    }
    $Result.listenerPid = $Listeners[0].OwningProcess
    try {
        if ($Name -eq 'Comfy') {
            $Stats = Read-LocalJson "$Url/system_stats"
            $Argv = @($Stats.system.argv)
            $Result.owned = (Has-Option $Argv '--base-directory' $RunDir -IsPath) -and
                (Has-Option $Argv '--models-directory' $ModelRoot -IsPath) -and
                (Has-Option $Argv '--listen' '127.0.0.1') -and (Has-Option $Argv '--port' '47844')
            if (-not $Result.owned) { throw 'Comfy service does not use this project runtime/models' }
            foreach ($Node in @('TextEncodeQwenImage21', 'QwenImage21Cache')) {
                $Schema = Read-LocalJson "$Url/object_info/$Node"
                if (-not $Schema.PSObject.Properties[$Node]) { throw "Missing required node: $Node" }
            }
            $Launch = Get-ComfyLaunchArguments
            $RequestedArgv = if ($Launch) { @($Launch.arguments) } else { @() }
            $EffectiveHeadroomRaw = Get-OptionValue $Argv '--vram-headroom'
            $EffectiveHeadroom = $null
            if ($null -ne $EffectiveHeadroomRaw) {
                try { $EffectiveHeadroom = [double]::Parse([string]$EffectiveHeadroomRaw, [Globalization.CultureInfo]::InvariantCulture) } catch { $EffectiveHeadroom = $null }
            }
            $EffectiveDynamicVram = Test-DynamicVramDefault $Argv
            $RequestedHeadroom = if ($Launch -and $Launch.headroomRequested) { [double]$ComfyVramHeadroomGb } else { $null }
            $HeadroomActive = $EffectiveDynamicVram -and $null -ne $EffectiveHeadroom -and $EffectiveHeadroom -ge [double]$ComfyVramHeadroomGb
            $EffectivePriority = Get-ProcessPriorityClass $Result.listenerPid
            $PriorityActive = $EffectivePriority -eq $ComfyPriorityClass
            $Policy = [ordered]@{
                version = 'local-services-resource-policy/1'
                service = 'Comfy'
                dynamicVramEffective = $EffectiveDynamicVram
                headroomSupportedByLocalCli = [bool]($Launch -and $Launch.headroomSupported)
                vramHeadroomRequestedGb = $RequestedHeadroom
                vramHeadroomEffectiveGb = $EffectiveHeadroom
                vramHeadroomActive = $HeadroomActive
                readyConservative = $HeadroomActive
                readyConservativeScope = 'vram-headroom-only'
                restartRequiredForConservative = (-not $HeadroomActive)
                cpuThreadLimitRequested = $ComfyThreadLimit
                cpuThreadEnvNames = @($ComfyThreadEnvNames)
                cpuThreadEnvEffective = $null
                cpuThreadEnvEvidence = 'newly started project process receives process-scoped values; an already-running process environment is not queried here'
                priorityClassRequested = $ComfyPriorityClass
                priorityClassEffective = $EffectivePriority
                priorityClassActive = $PriorityActive
                priorityClassScope = 'newly started project-owned process only; an existing service is inspected, not restarted or re-prioritized'
                strictGpuUtilizationCap = $false
                nvmlEnforcement = $false
                note = '--vram-headroom is a DynamicVRAM target, not a strict GPU-utilization cap. BelowNormal is a process CPU scheduling priority only; it is not a GPU-utilization cap. Actual peak memory must be measured in a real run; this health check does not enforce an NVML limit.'
            }
            $Result.priorityClass = [ordered]@{
                requested = $ComfyPriorityClass
                effective = $EffectivePriority
                active = $PriorityActive
            }
            $Result.version = $Stats.system.comfyui_version
            $Result.requestedArgv = @($RequestedArgv)
            $Result.effectiveArgv = @($Argv)
            $Result.resourcePolicy = $Policy
            if (-not $HeadroomActive) { $Result.restartInstruction = Get-ComfyRestartInstruction $Result.listenerPid $Policy }
            $Result.healthy = $true
        } else {
            $Process = Get-CimInstance Win32_Process -Filter "ProcessId=$($Result.listenerPid)"
            $Command = $Process.CommandLine.Replace('/', '\')
            $Result.owned = (Same-Path $Process.ExecutablePath $Llama) -and
                $Command.Contains($VisionModel.Replace('/', '\')) -and $Command.Contains($VisionProjector.Replace('/', '\')) -and
                ($Command -match '(?:^|\s)"?-ngl"?\s+"?0"?(?:\s|$)') -and $Command.Contains('--no-mmproj-offload')
            if (-not $Result.owned) { throw 'Vision listener does not match project CPU model and engine' }
            $Health = Read-LocalJson "$Url/health"
            $Models = Read-LocalJson "$Url/v1/models"
            $Result.healthy = $Health.status -eq 'ok' -and @($Models.data | Where-Object { $_.id -eq 'local-vision' }).Count -eq 1
            if (-not $Result.healthy) { throw 'Vision health/model identity mismatch' }
            $Result.device = 'CPU only'
        }
        $Result.reason = 'ready'
    } catch { $Result.reason = $_.Exception.Message }
    [pscustomobject]$Result
}
function Check-Models([string]$Name) {
    $LockName = if ($Name -eq 'Comfy') { 'qwen21.json' } else { 'vision.json' }
    $Lock = Get-Content -LiteralPath (Join-Path $Root "config\model-locks\$LockName") -Raw | ConvertFrom-Json
    $Checked = @()
    foreach ($File in $Lock.files) {
        if ($File.role -eq 'engine-archive') { continue }
        $Destination = [IO.Path]::GetFullPath((Join-Path $Root $File.path))
        if (-not $Destination.StartsWith($Root + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Model lock path escapes project' }
        $Present = Test-Path -LiteralPath $Destination -PathType Leaf
        $SizeOK = $Present -and (Get-Item -LiteralPath $Destination).Length -eq $File.bytes
        $HashOK = $null
        if ($VerifyModels -and $SizeOK) { $HashOK = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant() -eq $File.sha256 }
        $Checked += [pscustomobject]@{ path = $File.path; exists = $Present; sizeMatches = $SizeOK; sha256Matches = $HashOK }
    }
    $Passed = @($Checked | Where-Object { -not $_.sizeMatches -or $_.sha256Matches -eq $false }).Count -eq 0
    [pscustomobject]@{ ok = $Passed; verification = $(if ($VerifyModels) { 'size-and-sha256' } else { 'size-only; use -VerifyModels for fresh hashes' }); files = $Checked }
}
function Save-Json([string]$Filename, $Value) {
    $Text = $Value | ConvertTo-Json -Depth 12
    $Temporary = "$Filename.$([Guid]::NewGuid().ToString('N')).tmp"
    [IO.File]::WriteAllText($Temporary, $Text + "`n", [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $Temporary -Destination $Filename -Force
}
function Start-Owned([string]$Name) {
    $Port = if ($Name -eq 'Comfy') { 47844 } else { 47845 }
    if (@(Get-Listeners $Port).Count) { throw "Port $Port became occupied; inspect it instead of replacing a service" }
    $Overrides = @{}
    $RuntimePolicy = $null
    if ($Name -eq 'Comfy') {
        if (-not $ComfyPython -or -not $ComfySource) { throw 'Set -ComfyPython and -ComfySource on a new machine' }
        $Launch = Get-ComfyLaunchArguments
        if (-not $Launch) { throw 'Cannot determine the Comfy launch command' }
        $Executable = $Launch.executable
        $Main = $Launch.main
        if (-not (Test-Path -LiteralPath $Executable -PathType Leaf) -or -not (Test-Path -LiteralPath $Main -PathType Leaf)) { throw 'Comfy Python or main.py is missing' }
        $SourceLock = Get-Content -LiteralPath (Join-Path $Root 'config\runtime-sources.json') -Raw | ConvertFrom-Json
        foreach ($Entry in $SourceLock.comfyui.files.PSObject.Properties) {
            $SourceFile = Join-Path $ComfySource $Entry.Name
            if (-not (Test-Path -LiteralPath $SourceFile -PathType Leaf) -or
                (Get-FileHash -LiteralPath $SourceFile -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Entry.Value) {
                throw "Comfy source differs from verified revision: $($Entry.Name); review compatibility before starting"
            }
        }
        if (-not $Launch.headroomSupported) { throw 'Local Comfy CLI does not expose --vram-headroom; refusing to start without the requested conservative headroom policy' }
        if (-not $Launch.dynamicVramDefault) { throw 'Comfy launch is not using default DynamicVRAM; refusing to claim the headroom policy' }
        $Arguments = @($Launch.arguments)
        foreach ($NamePart in @('input', 'output', 'temp', 'user', 'previews')) {
            New-Item -ItemType Directory -Path (Join-Path $RunDir $NamePart) -Force | Out-Null
        }
        $Overrides.PYTHONDONTWRITEBYTECODE = '1'
        $Overrides.HF_HUB_OFFLINE = '1'
        $Overrides.TRANSFORMERS_OFFLINE = '1'
        foreach ($Entry in @{
            HF_HOME = 'huggingface'; XDG_CACHE_HOME = 'xdg'; TORCH_HOME = 'torch'; TORCH_EXTENSIONS_DIR = 'torch-extensions';
            TORCHINDUCTOR_CACHE_DIR = 'torchinductor'; TRITON_CACHE_DIR = 'triton'; CUDA_CACHE_PATH = 'cuda';
            NUMBA_CACHE_DIR = 'numba'; MPLCONFIGDIR = 'matplotlib'; TEMP = 'temp'; TMP = 'temp'
        }.GetEnumerator()) {
            $Directory = Join-Path $Local "cache\$($Entry.Value)"
            New-Item -ItemType Directory -Path $Directory -Force | Out-Null
            $Overrides[$Entry.Key] = $Directory
        }
        foreach ($ThreadVariable in $ComfyThreadEnvNames) { $Overrides[$ThreadVariable] = [string]$ComfyThreadLimit }
        $RuntimePolicy = [ordered]@{
            version = 'local-services-resource-policy/1'
            service = 'Comfy'
            dynamicVramDefault = $Launch.dynamicVramDefault
            vramHeadroomRequestedGb = [double]$ComfyVramHeadroomGb
            vramHeadroomArgRequested = $Launch.headroomRequested
            cpuThreadLimitRequested = $ComfyThreadLimit
            cpuThreadEnvNames = @($ComfyThreadEnvNames)
            cpuThreadEnvScope = 'spawned-process-only; no host-global environment change'
            priorityClassRequested = $ComfyPriorityClass
            priorityClassEffective = $null
            priorityClassApplied = $false
            priorityClassError = $null
            priorityClassScope = 'newly started project-owned process only'
            strictGpuUtilizationCap = $false
            nvmlEnforcement = $false
            note = '--vram-headroom is a DynamicVRAM target, not a strict GPU-utilization cap. BelowNormal is a process CPU scheduling priority only, not a GPU-utilization cap. Peak GPU memory must be measured in a real run; no NVML enforcement is promised.'
        }
        $Runtime = Join-Path $RunDir 'runtime.json'
    } else {
        $Executable = $Llama
        $Arguments = @('-m', $VisionModel, '--mmproj', $VisionProjector, '-ngl', '0', '--no-mmproj-offload',
            '--threads', '6', '--threads-batch', '6', '--ctx-size', '4096', '--parallel', '1', '--image-max-tokens', '1024',
            '--host', '127.0.0.1', '--port', '47845', '--alias', 'local-vision', '--no-webui')
        $Runtime = Join-Path $Local 'vision-vlm-runtime.json'
    }
    if (-not (Test-Path -LiteralPath $Executable -PathType Leaf)) { throw "Executable missing: $Executable" }
    # Quotes/newlines are disallowed in these fixed filesystem/option arguments.
    foreach ($Argument in $Arguments) { if ($Argument -match '["\r\n]' -or $Argument.EndsWith('\')) { throw 'Unsupported quote/newline/trailing slash in launch argument' } }
    $ArgumentLine = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $Prefix = Join-Path $Local ("service-$($Name.ToLowerInvariant())-" + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'))
    $Previous = @{}
    try {
        foreach ($Entry in $Overrides.GetEnumerator()) {
            $Previous[$Entry.Key] = [Environment]::GetEnvironmentVariable($Entry.Key, 'Process')
            [Environment]::SetEnvironmentVariable($Entry.Key, $Entry.Value, 'Process')
        }
        $Spawned = Start-Process -FilePath $Executable -ArgumentList $ArgumentLine -WorkingDirectory $Root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$Prefix.stdout.log" -RedirectStandardError "$Prefix.stderr.log"
    } finally {
        foreach ($Entry in $Previous.GetEnumerator()) { [Environment]::SetEnvironmentVariable($Entry.Key, $Entry.Value, 'Process') }
    }
    $PriorityEffective = $null
    $PriorityError = $null
    if ($Name -eq 'Comfy') {
        try {
            $Spawned.Refresh()
            $Spawned.PriorityClass = [Diagnostics.ProcessPriorityClass]::BelowNormal
            $PriorityEffective = $Spawned.PriorityClass.ToString()
        } catch {
            $PriorityError = $_.Exception.Message
        }
        if ($RuntimePolicy) {
            $RuntimePolicy.priorityClassEffective = $PriorityEffective
            $RuntimePolicy.priorityClassApplied = ($PriorityEffective -eq $ComfyPriorityClass)
            $RuntimePolicy.priorityClassError = $PriorityError
        }
    }
    $Record = [ordered]@{ workspace = $Root; name = $Name; pid = $Spawned.Id; port = $Port; url = "http://127.0.0.1:$Port";
        command = @($Executable) + $Arguments; requestedArgv = @($Executable) + $Arguments;
        startedAt = [DateTime]::UtcNow.ToString('o'); healthy = $false;
        stdout = "$Prefix.stdout.log"; stderr = "$Prefix.stderr.log" }
    if ($Name -eq 'Comfy') {
        $Record.priorityClass = [ordered]@{
            requested = $ComfyPriorityClass
            effective = $PriorityEffective
            applied = ($PriorityEffective -eq $ComfyPriorityClass)
            error = $PriorityError
        }
    }
    if ($RuntimePolicy) { $Record.resourcePolicy = $RuntimePolicy }
    Save-Json $Runtime $Record
    $Deadline = [DateTime]::UtcNow.AddSeconds($WaitSeconds)
    do {
        $Health = Service-Health $Name
        if ($Health.healthy) {
            $Record.healthy = $true
            $Record.readyAt = [DateTime]::UtcNow.ToString('o')
            if ($Record.resourcePolicy -and $Health.resourcePolicy) {
                $Record.resourcePolicy.priorityClassEffective = $Health.resourcePolicy.priorityClassEffective
                $Record.resourcePolicy.priorityClassApplied = $Health.resourcePolicy.priorityClassActive
            }
            if ($Record.priorityClass) { $Record.priorityClass.effective = $Health.priorityClass.effective }
            Save-Json $Runtime $Record
            return $Health
        }
        if ($Spawned.HasExited) { throw "Owned $Name process exited $($Spawned.ExitCode); see $Prefix.stderr.log" }
        Start-Sleep -Milliseconds 500
    } while ([DateTime]::UtcNow -lt $Deadline)
    throw "Owned $Name process has not become healthy; PID $($Spawned.Id) retained, inspect logs; no restart attempted"
}

$Results = @()
foreach ($Name in $(if ($Service -eq 'All') { @('Comfy', 'Vision') } else { @($Service) })) {
    try {
        $Models = Check-Models $Name
        $Health = Service-Health $Name
        $Action = 'checked'
        if (-not $CheckOnly) {
            if ($Health.healthy -and $Health.owned) { $Action = 'reused' }
            elseif ($Health.reason -ne 'not-listening') { throw "Existing $Name listener is not healthy/owned: $($Health.reason); no restart attempted" }
            elseif (-not $Models.ok) { throw "Missing or changed $Name model files; restore from config/model-locks (no automatic download)" }
            else { $Health = Start-Owned $Name; $Action = 'started' }
        }
        $Results += [pscustomobject]@{ service = $Name; action = $Action; health = $Health; models = $Models; resourcePolicy = $Health.resourcePolicy; ok = $Health.healthy -and $Health.owned -and $Models.ok }
    } catch { $Results += [pscustomobject]@{ service = $Name; ok = $false; action = 'inspect-required'; error = $_.Exception.Message } }
}
$ComfyResult = @($Results | Where-Object { $_.service -eq 'Comfy' })[0]
$ComfyPolicy = if ($ComfyResult -and $ComfyResult.health) { $ComfyResult.health.resourcePolicy } else { $null }
$Report = [ordered]@{ schema = 'live2d-local-services/1'; checkedAt = [DateTime]::UtcNow.ToString('o'); workspace = $Root;
    checkOnly = [bool]$CheckOnly; freshModelHashes = [bool]$VerifyModels; services = $Results;
    inferenceSubmitted = $false; existingProcessesStopped = $false; downloadsPerformed = $false }
$Report.resourcePolicy = [ordered]@{
    comfy = $ComfyPolicy
    comfyConservativeReady = $(if ($ComfyPolicy) { [bool]$ComfyPolicy.readyConservative } else { $null })
    comfyPriorityClassRequested = $(if ($ComfyPolicy) { $ComfyPolicy.priorityClassRequested } else { $ComfyPriorityClass })
    comfyPriorityClassEffective = $(if ($ComfyPolicy) { $ComfyPolicy.priorityClassEffective } else { $null })
    comfyPriorityClassActive = $(if ($ComfyPolicy) { [bool]$ComfyPolicy.priorityClassActive } else { $null })
    note = 'Conservative readiness is reported only from the running process effective argv (or a confirmed headroom launch). It is a VRAM target plus a request-scoped CPU thread limit and a BelowNormal CPU scheduling priority for newly started project Comfy processes; it is not a strict GPU-utilization cap and no NVML enforcement is claimed.'
}
New-Item -ItemType Directory -Path $Local -Force | Out-Null
Save-Json (Join-Path $Local 'local-services-diagnostic.json') $Report
$Report | ConvertTo-Json -Depth 12
if (@($Results | Where-Object { -not $_.ok }).Count) { exit 1 }
