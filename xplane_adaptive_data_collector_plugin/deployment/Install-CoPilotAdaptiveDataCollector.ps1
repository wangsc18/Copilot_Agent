[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$XPlaneRoot,

    [switch]$ForceProfiles,
    [switch]$ForceConfig
)

$ErrorActionPreference = "Stop"

function Copy-VersionedFile {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][bool]$Replace
    )
    if (Test-Path -LiteralPath $Destination) {
        $oldHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Destination).Hash
        $newHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $Source).Hash
        if ($oldHash -eq $newHash) { return }
        if (-not $Replace) {
            Write-Warning "Keeping locally modified file: $Destination"
            return
        }
        $backup = "$Destination.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Copy-Item -LiteralPath $Destination -Destination $backup
        Write-Host "Backed up: $backup" -ForegroundColor Yellow
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
}

function Test-PackageChecksums {
    $checksumPath = Join-Path $PSScriptRoot "SHA256SUMS.txt"
    if (-not (Test-Path -LiteralPath $checksumPath)) { throw "Missing SHA256SUMS.txt" }
    foreach ($line in Get-Content -LiteralPath $checksumPath -Encoding UTF8) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        if ($line -notmatch '^([0-9A-Fa-f]{64})  (.+)$') { throw "Invalid checksum line: $line" }
        $expected = $Matches[1].ToUpperInvariant()
        $relative = $Matches[2].Replace('/', '\')
        if ([IO.Path]::IsPathRooted($relative) -or $relative.Split('\') -contains '..') {
            throw "Unsafe checksum path: $relative"
        }
        $path = Join-Path $PSScriptRoot $relative
        if (-not (Test-Path -LiteralPath $path)) { throw "Package file is missing: $relative" }
        $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash
        if ($actual -ne $expected) { throw "Package checksum failed: $relative" }
    }
}

Test-PackageChecksums
$resolvedRoot = (Resolve-Path -LiteralPath $XPlaneRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $resolvedRoot "X-Plane.exe"))) {
    throw "X-Plane.exe was not found under: $resolvedRoot"
}
if (Get-Process -Name "X-Plane" -ErrorAction SilentlyContinue) {
    throw "Close X-Plane before installing or updating the plugin."
}

$payload = Join-Path $PSScriptRoot "payload"
$sourcePlugin = Join-Path $payload "Resources\plugins\CoPilotAdaptiveDataCollector\64\win.xpl"
$sourceCollector = Join-Path $payload "CoPilotAdaptiveDataCollector"
$destinationPluginDir = Join-Path $resolvedRoot "Resources\plugins\CoPilotAdaptiveDataCollector\64"
$destinationCollector = Join-Path $resolvedRoot "CoPilotAdaptiveDataCollector"
$destinationProfiles = Join-Path $destinationCollector "profiles"
New-Item -ItemType Directory -Path $destinationPluginDir -Force | Out-Null
New-Item -ItemType Directory -Path $destinationProfiles -Force | Out-Null

Copy-VersionedFile -Source $sourcePlugin -Destination (Join-Path $destinationPluginDir "win.xpl") -Replace $true
Unblock-File -LiteralPath (Join-Path $destinationPluginDir "win.xpl") -ErrorAction SilentlyContinue

Get-ChildItem -LiteralPath (Join-Path $sourceCollector "profiles") -Filter "*.json" -File | ForEach-Object {
    Copy-VersionedFile -Source $_.FullName -Destination (Join-Path $destinationProfiles $_.Name) -Replace ([bool]$ForceProfiles)
}
Copy-VersionedFile -Source (Join-Path $sourceCollector "training_catalog.json") `
    -Destination (Join-Path $destinationCollector "training_catalog.json") -Replace ([bool]$ForceConfig)
Copy-VersionedFile -Source (Join-Path $sourceCollector "event_types.json") `
    -Destination (Join-Path $destinationCollector "event_types.json") -Replace ([bool]$ForceConfig)

$sitePath = Join-Path $destinationCollector "site.json"
if (-not (Test-Path -LiteralPath $sitePath)) {
    Copy-Item -LiteralPath (Join-Path $sourceCollector "site.example.json") -Destination $sitePath
}
$setupPath = Join-Path $destinationCollector "session_setup.json"
if (-not (Test-Path -LiteralPath $setupPath)) {
    Copy-Item -LiteralPath (Join-Path $sourceCollector "session_setup.example.json") -Destination $setupPath
}

Write-Host ""
Write-Host "Adaptive collector installation completed." -ForegroundColor Green
Write-Host "Plugin: $(Join-Path $destinationPluginDir 'win.xpl')"
Write-Host "Configuration: $destinationCollector"
Write-Host "Required next step: edit site.json, then start X-Plane and run guided calibration." -ForegroundColor Cyan
