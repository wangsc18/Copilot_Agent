[CmdletBinding()]
param([string]$Version = "0.5.0")

$ErrorActionPreference = "Stop"
$project = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$binary = Join-Path $project "build_output\CoPilotAdaptiveDataCollector\64\Release\win.xpl"
$manager = Join-Path $project "build_output\CoPilotCollectorManager\Release\CoPilotCollectorManager.exe"
$videoFinalizer = Join-Path $project "build_output\CoPilotVideoFinalizer\Release\CoPilotVideoFinalizer.exe"
$audioProbe = Join-Path $project "build_output\AudioCaptureProbe\Release\AudioCaptureProbe.exe"
$repositoryRoot = (Resolve-Path (Join-Path $project "..")).Path
$ffmpegRoot = Join-Path $repositoryRoot "standalone-video-annotator\vendor\ffmpeg"
$ffmpeg = Join-Path $ffmpegRoot "windows-x64\ffmpeg.exe"
$ffmpegLicense = Join-Path $ffmpegRoot "LICENSE"
$ffmpegSource = Join-Path $ffmpegRoot "README.txt"
if (-not (Test-Path -LiteralPath $binary)) { throw "Build the Release plugin first: $binary" }
if (-not (Test-Path -LiteralPath $manager)) { throw "Build the Release manager first: $manager" }
if (-not (Test-Path -LiteralPath $videoFinalizer)) { throw "Build the Release video finalizer first: $videoFinalizer" }
if (-not (Test-Path -LiteralPath $audioProbe)) { throw "Build the Release audio probe first: $audioProbe" }
if (-not (Test-Path -LiteralPath $ffmpeg)) { throw "Bundled FFmpeg is missing: $ffmpeg" }
if (-not (Test-Path -LiteralPath $ffmpegLicense)) { throw "Bundled FFmpeg license is missing: $ffmpegLicense" }
if (-not (Test-Path -LiteralPath $ffmpegSource)) { throw "Bundled FFmpeg source notice is missing: $ffmpegSource" }
$releaseRoot = Join-Path $project "release"
$packageName = "CoPilotAdaptiveDataCollector-Windows-x64-v$Version"
$package = Join-Path $releaseRoot $packageName
$zip = Join-Path $releaseRoot "$packageName.zip"
$releaseFull = [IO.Path]::GetFullPath($releaseRoot).TrimEnd('\') + '\'
$packageFull = [IO.Path]::GetFullPath($package)
if (-not $packageFull.StartsWith($releaseFull, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to replace a package outside the release directory: $packageFull"
}
if (Test-Path -LiteralPath $package) { Remove-Item -LiteralPath $package -Recurse -Force }
New-Item -ItemType Directory -Path (Join-Path $package "payload\Resources\plugins\CoPilotAdaptiveDataCollector\64") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $package "payload\CoPilotAdaptiveDataCollector\profiles") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $package "payload\CoPilotAdaptiveDataCollector\tools") -Force | Out-Null

Copy-Item -LiteralPath $binary -Destination (Join-Path $package "payload\Resources\plugins\CoPilotAdaptiveDataCollector\64\win.xpl")
Get-ChildItem -LiteralPath (Join-Path $project "profiles") -Filter "*.json" -File | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector\profiles")
}
Copy-Item -LiteralPath (Join-Path $project "config\training_catalog.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath (Join-Path $project "config\event_types.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath (Join-Path $project "config\site.example.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath (Join-Path $project "config\session_setup.example.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath (Join-Path $project "config\audio.example.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath (Join-Path $project "config\video.example.json") -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector")
Copy-Item -LiteralPath $ffmpeg -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector\tools\ffmpeg.exe")
Copy-Item -LiteralPath $videoFinalizer -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector\tools\CoPilotVideoFinalizer.exe")
Copy-Item -LiteralPath $ffmpegLicense -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector\tools\FFmpeg-LICENSE.txt")
Copy-Item -LiteralPath $ffmpegSource -Destination (Join-Path $package "payload\CoPilotAdaptiveDataCollector\tools\FFmpeg-SOURCE.txt")
Copy-Item -LiteralPath $manager -Destination (Join-Path $package "CoPilotCollectorManager.exe")
Copy-Item -LiteralPath $audioProbe -Destination (Join-Path $package "AudioCaptureProbe.exe")
Copy-Item -LiteralPath (Join-Path $project "SCHOOL_USER_GUIDE.txt") -Destination (Join-Path $package "READ_ME_FIRST.txt")
Copy-Item -LiteralPath (Join-Path $project "INSTALL_TEST_GUIDE.md") -Destination $package
Copy-Item -LiteralPath (Join-Path $project "VIDEO_CAPTURE_TEST_GUIDE.md") -Destination $package
Copy-Item -LiteralPath (Join-Path $project "LOCAL_AUDIO_TEST_GUIDE.md") -Destination $package
Copy-Item -LiteralPath (Join-Path $project "PROFILE_AUTHORING_GUIDE.md") -Destination $package
Copy-Item -LiteralPath (Join-Path $project "THIRD_PARTY_NOTICES.md") -Destination $package

$base = (Resolve-Path -LiteralPath $package).Path
$checksumLines = Get-ChildItem -LiteralPath $base -Recurse -File | Sort-Object FullName | ForEach-Object {
    $relative = $_.FullName.Substring($base.Length + 1).Replace('\', '/')
    "$((Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash)  $relative"
}
$utf8NoBom = [Text.UTF8Encoding]::new($false)
[IO.File]::WriteAllLines((Join-Path $package "SHA256SUMS.txt"), [string[]]$checksumLines, $utf8NoBom)
Compress-Archive -LiteralPath $package -DestinationPath $zip -CompressionLevel Optimal -Force
Write-Host "Package: $zip"
Write-Host "SHA256: $((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash)"
