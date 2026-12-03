param(
    [Parameter(Mandatory)][ValidateSet('Push','Pull','Verify')][string]$Mode,
    [string]$RunId,
    [string]$SshHost = 'zhonghuatian@211.81.48.70'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$remote = '/home/zhonghuatian/polybench2026/stage2a_bcp'
if ($RunId -and $RunId -notmatch '^[A-Za-z0-9_-]+$') { throw 'RunId must contain only letters, digits, underscores, or hyphens.' }
if ($Mode -eq 'Pull' -and -not $RunId) { throw 'Pull requires -RunId.' }

$inputs = @(
    'data/BCPs.xlsx', 'data/diblock.csv', 'data/source_manifest.json', 'data/audit.json',
    'source_stage1/1_2_transformer.py', 'source_stage1/1_2_best.pt',
    'src/bcp_bigsmiles_adapter.py', 'src/2_0_bcp_audit.py',
    'src/mesoscale_model.py', 'src/2_1_bcp_transfer.py',
    'slurm/run_stage2a.slurm', 'sync/sync_stage2.ps1'
)
$results = if ($RunId) { @(
    "runs/$RunId/2_1_stage2a.png", "runs/$RunId/2_1_stage2a.json",
    "runs/$RunId/2_1_best_mesoscale_encoder.pt"
) } else { @() }

function RemoteHash([string]$relative) {
    $output = & ssh $SshHost "sha256sum '$remote/$relative' 2>/dev/null"
    if ($LASTEXITCODE -ne 0) { return $null }
    return ($output -split '\s+')[0].ToLowerInvariant()
}
function LocalHash([string]$relative) {
    $path = Join-Path $root ($relative -replace '/', '\')
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
}
function Check([string]$relative) {
    $localHash = LocalHash $relative
    $remoteHash = RemoteHash $relative
    $state = if (-not $localHash) { 'local missing' } elseif (-not $remoteHash) { 'remote missing' } elseif ($localHash -eq $remoteHash) { 'matched' } else { 'mismatch' }
    Write-Host "$state`t$relative"
    return $state -eq 'matched'
}

if ($Mode -eq 'Push') {
    & ssh $SshHost "mkdir -p '$remote/data' '$remote/source_stage1' '$remote/src' '$remote/slurm' '$remote/logs' '$remote/runs' '$remote/sync'"
    if ($LASTEXITCODE -ne 0) { throw 'Could not create remote Stage 2A directories.' }
    foreach ($relative in $inputs) {
        $path = Join-Path $root ($relative -replace '/', '\')
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing local input: $relative" }
        $localHash = LocalHash $relative
        $remoteHash = RemoteHash $relative
        if ($localHash -eq $remoteHash) { Write-Host "matched`t$relative"; continue }
        if ($remoteHash) {
            $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
            & ssh $SshHost "cp -p '$remote/$relative' '$remote/$relative.backup_$stamp'"
            if ($LASTEXITCODE -ne 0) { throw "Could not preserve remote version: $relative" }
        }
        & scp $path "${SshHost}:$remote/$relative"
        if ($LASTEXITCODE -ne 0 -or -not (Check $relative)) { throw "Push verification failed: $relative" }
    }
} elseif ($Mode -eq 'Pull') {
    foreach ($relative in $results) {
        $remoteHash = RemoteHash $relative
        if (-not $remoteHash) { throw "Missing remote result: $relative" }
        $path = Join-Path $root ($relative -replace '/', '\')
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
        $localHash = LocalHash $relative
        if ($localHash -eq $remoteHash) { Write-Host "matched`t$relative"; continue }
        if ($localHash) {
            $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
            Copy-Item -LiteralPath $path -Destination "$path.backup_$stamp"
        }
        & scp "${SshHost}:$remote/$relative" $path
        if ($LASTEXITCODE -ne 0 -or -not (Check $relative)) { throw "Pull verification failed: $relative" }
    }
} else {
    $missing = @()
    foreach ($relative in ($inputs + $results)) {
        if (-not (Check $relative)) { $missing += $relative }
    }
    if ($missing.Count) { throw "Verification failed for $($missing.Count) file(s)." }
}
