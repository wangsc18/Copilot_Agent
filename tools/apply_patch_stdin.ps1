$ErrorActionPreference = 'Stop'
$lines = [System.Collections.Generic.List[string]]::new()
while ($true) {
    $line = [Console]::ReadLine()
    if ($null -eq $line) { break }
    $lines.Add($line)
    if ($line -eq '*** End Patch') { break }
}
if ($lines.Count -eq 0) { exit 2 }
$patch = [string]::Join([Environment]::NewLine, $lines)
& apply_patch $patch
exit $LASTEXITCODE
