param([switch]$Freeze)

# User-operated only: agents must never invoke -Freeze automatically.
if (-not $Freeze) {
    $taskRoot = Split-Path -Parent $PSScriptRoot
    & (Join-Path $taskRoot ".local\see-through-env\Scripts\python.exe") -B (Join-Path $taskRoot "tools\frozen_docs.py")
    exit $LASTEXITCODE
}

$ErrorActionPreference = 'Stop'
$projectRoot = 'E:\work\Programming\live2D generator'
$freezeNames = @('AGENTS.md', 'TOOL.md', 'LAYER.md', 'RIGGING.md')
$freezeLockPath = Join-Path $projectRoot 'FROZEN_DOCS.lock.json'
$freezeRecords = @($freezeNames | ForEach-Object {
    $freezeDocPath = Join-Path $projectRoot $_
    [ordered]@{ file = $_; sha256 = (Get-FileHash -LiteralPath $freezeDocPath -Algorithm SHA256).Hash.ToLowerInvariant(); bytes = (Get-Item -LiteralPath $freezeDocPath).Length }
})
foreach ($freezeRecord in $freezeRecords) {
    $freezeCheckPath = Join-Path $projectRoot $freezeRecord.file
    if ((Get-FileHash -LiteralPath $freezeCheckPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $freezeRecord.sha256 -or (Get-Item -LiteralPath $freezeCheckPath).Length -ne $freezeRecord.bytes) { throw '文件在冻结期间发生变化，请先保存，再重试。' }
}
$freezeBackupDir = Join-Path $projectRoot '.local\backups'
[IO.Directory]::CreateDirectory($freezeBackupDir) | Out-Null
if (Test-Path -LiteralPath $freezeLockPath) {
    $freezeBackupPath = Join-Path $freezeBackupDir ('FROZEN_DOCS.lock.user-' + (Get-Date -Format 'yyyyMMddTHHmmssfff') + '-' + [guid]::NewGuid().ToString('N') + '.json')
    Copy-Item -LiteralPath $freezeLockPath -Destination $freezeBackupPath
}
$freezeData = [ordered]@{ schema = 'live2d-frozen-docs/1'; locked_at = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'); owner = 'user'; agent_permission = 'read-only'; files = $freezeRecords }
$freezeTempPath = $freezeLockPath + '.' + [guid]::NewGuid().ToString('N') + '.tmp'
[IO.File]::WriteAllText($freezeTempPath, (($freezeData | ConvertTo-Json -Depth 8) + [Environment]::NewLine), [Text.UTF8Encoding]::new($false))
Move-Item -LiteralPath $freezeTempPath -Destination $freezeLockPath -Force
'四份文档已冻结。'
