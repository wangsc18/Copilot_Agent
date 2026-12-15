[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SessionDir,

    [switch]$RequireFormalCandidate
)

$ErrorActionPreference = "Stop"
$failures = New-Object System.Collections.Generic.List[string]
$warnings = New-Object System.Collections.Generic.List[string]
function Fail([string]$Message) { $script:failures.Add($Message) }
function Warn([string]$Message) { $script:warnings.Add($Message) }

function Read-JsonFile([string]$Path, [string]$Label) {
    try { return Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { Fail "$Label is not valid JSON: $($_.Exception.Message)"; return $null }
}

function Read-JsonLines([string]$Path, [string]$Label) {
    $records = New-Object System.Collections.Generic.List[object]
    $lineNumber = 0
    foreach ($line in Get-Content -LiteralPath $Path -Encoding UTF8) {
        $lineNumber += 1
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        try { $records.Add(($line | ConvertFrom-Json)) }
        catch { Fail "$Label has invalid JSON at line $lineNumber." }
    }
    return $records
}

function Median([double[]]$Values) {
    if (-not $Values -or $Values.Count -eq 0) { return $null }
    $ordered = @($Values | Sort-Object)
    $middle = [int][Math]::Floor($ordered.Count / 2)
    if (($ordered.Count % 2) -eq 1) { return [double]$ordered[$middle] }
    return ([double]$ordered[$middle - 1] + [double]$ordered[$middle]) / 2.0
}

$session = (Resolve-Path -LiteralPath $SessionDir).Path
if ($session.EndsWith('.partial')) { Fail "A .partial session is incomplete and cannot be accepted." }
$required = @(
    "manifest.json", "profile_snapshot.json", "calibration_snapshot.json", "session_setup_snapshot.json", "controls.jsonl",
    "states.jsonl", "instructor_marks.jsonl", "session_summary.json", "checksums.sha256"
)
foreach ($name in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $session $name))) { Fail "Missing required file: $name" }
}
if ($failures.Count -gt 0) {
    $failures | ForEach-Object { Write-Host "FAIL: $_" -ForegroundColor Red }
    exit 2
}

foreach ($line in Get-Content -LiteralPath (Join-Path $session "checksums.sha256") -Encoding UTF8) {
    if ($line -notmatch '^([0-9A-Fa-f]{64})  (.+)$') { Fail "Invalid checksum line: $line"; continue }
    $relative = $Matches[2].Replace('/', '\')
    if ([IO.Path]::IsPathRooted($relative) -or $relative.Split('\') -contains '..') {
        Fail "Unsafe checksum path: $relative"; continue
    }
    $path = Join-Path $session $relative
    if (-not (Test-Path -LiteralPath $path)) { Fail "Checksum references missing file: $relative"; continue }
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $Matches[1].ToUpperInvariant()) {
        Fail "Checksum mismatch: $($Matches[2])"
    }
}

$manifest = Read-JsonFile (Join-Path $session "manifest.json") "manifest.json"
$profile = Read-JsonFile (Join-Path $session "profile_snapshot.json") "profile_snapshot.json"
$summary = Read-JsonFile (Join-Path $session "session_summary.json") "session_summary.json"
$controls = @(Read-JsonLines (Join-Path $session "controls.jsonl") "controls.jsonl")
$states = @(Read-JsonLines (Join-Path $session "states.jsonl") "states.jsonl")
$marks = @(Read-JsonLines (Join-Path $session "instructor_marks.jsonl") "instructor_marks.jsonl")

if ($manifest) {
    if ([int]$manifest.schema_version -ne 1) { Fail "manifest schema_version must be 1." }
    if (-not [bool]$manifest.complete) { Fail "manifest is not complete." }
    if ([string]$manifest.control_semantics -ne "profile_ordered_raw_inputs") { Fail "Unexpected control_semantics." }
    $profileHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $session "profile_snapshot.json")).Hash
    if ($profileHash -ne [string]$manifest.profile.profile_sha256) { Fail "Profile snapshot hash does not match manifest." }
    $calibrationHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $session "calibration_snapshot.json")).Hash
    if ($calibrationHash -ne [string]$manifest.calibration.snapshot_sha256) { Fail "Calibration snapshot hash does not match manifest." }
}

$controlLength = if ($manifest) { [int]$manifest.control_vector_length } else { 0 }
$stateLength = if ($manifest) { [int]$manifest.state_vector_length } else { 0 }
$controlHz = if ($manifest) { [int]$manifest.sampling.control_hz } else { 0 }
$stateHz = if ($manifest) { [int]$manifest.sampling.state_hz } else { 0 }
if ($controlLength -lt 1 -or @($manifest.control_channels).Count -ne $controlLength) { Fail "Control vector schema is incomplete." }
if (@($manifest.state_channels).Count -ne $stateLength) { Fail "State vector schema is incomplete." }
for ($index = 0; $index -lt @($manifest.control_channels).Count; $index++) {
    if ([int]$manifest.control_channels[$index].index -ne $index) { Fail "Control channel indexes are not contiguous."; break }
}

$controlTimes = New-Object System.Collections.Generic.List[double]
for ($index = 0; $index -lt $controls.Count; $index++) {
    $record = $controls[$index]
    if ([int64]$record.seq -ne $index) { Fail "Control sequence is not contiguous at record $index."; break }
    $values = @($record.u)
    if ($values.Count -ne $controlLength) { Fail "Control vector length mismatch at record $index."; break }
    for ($channel = 0; $channel -lt $values.Count; $channel++) {
        try { $number = [double]$values[$channel] }
        catch { Fail "Non-numeric control value at record $index channel $channel."; break }
        if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) { Fail "Non-finite control value at record $index channel $channel."; break }
        if ([string]$manifest.control_channels[$channel].kind -eq "command_phase" -and
            ($number -lt 0 -or $number -gt 4 -or $number -ne [Math]::Truncate($number))) {
            Fail "Invalid command phase code at record $index channel $channel."; break
        }
    }
    $controlTimes.Add([double]$record.elapsed_us)
}
if ($controls.Count -eq 0) { Fail "controls.jsonl is empty." }
$controlDeltasMs = @()
for ($index = 1; $index -lt $controlTimes.Count; $index++) {
    $delta = ($controlTimes[$index] - $controlTimes[$index - 1]) / 1000.0
    if ($delta -le 0) { Fail "Control elapsed_us is not strictly increasing."; break }
    $controlDeltasMs += $delta
}
$controlMedian = Median $controlDeltasMs
if ($controlHz -gt 0 -and $null -ne $controlMedian) {
    $period = 1000.0 / $controlHz
    if ($controlMedian -lt 0.5 * $period -or $controlMedian -gt 1.5 * $period) {
        Fail "Control median interval $controlMedian ms is inconsistent with $controlHz Hz."
    }
}

$stateTimes = New-Object System.Collections.Generic.List[double]
for ($index = 0; $index -lt $states.Count; $index++) {
    $record = $states[$index]
    if ([int64]$record.seq -ne $index) { Fail "State sequence is not contiguous at record $index."; break }
    $values = @($record.x)
    if ($values.Count -ne $stateLength) { Fail "State vector length mismatch at record $index."; break }
    for ($channel = 0; $channel -lt $values.Count; $channel++) {
        try { $number = [double]$values[$channel] }
        catch { Fail "Non-numeric state value at record $index channel $channel."; break }
        if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) {
            Fail "Non-finite state value at record $index channel $channel."; break
        }
    }
    $stateTimes.Add([double]$record.elapsed_us)
}
$stateDeltasMs = @()
for ($index = 1; $index -lt $stateTimes.Count; $index++) {
    $delta = ($stateTimes[$index] - $stateTimes[$index - 1]) / 1000.0
    if ($delta -le 0) { Fail "State elapsed_us is not strictly increasing."; break }
    $stateDeltasMs += $delta
}
$stateMedian = Median $stateDeltasMs
if ($stateHz -gt 0 -and $stateLength -gt 0 -and $null -ne $stateMedian) {
    $period = 1000.0 / $stateHz
    if ($stateMedian -lt 0.5 * $period -or $stateMedian -gt 1.5 * $period) {
        Fail "State median interval $stateMedian ms is inconsistent with $stateHz Hz."
    }
}

if ($summary) {
    if (-not [bool]$summary.complete) { Fail "session_summary is not complete." }
    if ([bool]$summary.writer_failed) { Fail "The session writer reported a failure." }
    if (-not [bool]$summary.collection_valid) { Fail "collection_valid is false: $(@($summary.quality_reasons) -join ', ')" }
    if ($RequireFormalCandidate -and -not [bool]$summary.formal_training_candidate) {
        Fail "formal_training_candidate is false."
    }
    foreach ($warning in @($summary.quality_warnings)) { Warn "Session quality warning: $warning" }
}
if (@($marks | Where-Object { $_.kind -eq "session_end" }).Count -eq 0) { Fail "No session_end mark was found." }

Write-Host ""
Write-Host "Session: $session"
Write-Host "Mode: $($manifest.mode), Profile: $($manifest.profile.profile_id)"
Write-Host "Controls: $($controls.Count), vector=$controlLength, median=$controlMedian ms"
Write-Host "States: $($states.Count), vector=$stateLength, median=$stateMedian ms"
foreach ($message in $warnings) { Write-Host "WARN: $message" -ForegroundColor Yellow }
foreach ($message in $failures) { Write-Host "FAIL: $message" -ForegroundColor Red }
if ($failures.Count -gt 0) { Write-Host "RESULT: FAILED" -ForegroundColor Red; exit 2 }
Write-Host "RESULT: PASSED" -ForegroundColor Green
exit 0
