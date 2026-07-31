param(
    [string]$OutputPath = "data/benchmarks/video_smoke/architecture-demo.mp4"
)

$ErrorActionPreference = "Stop"
$resolvedOutput = [System.IO.Path]::GetFullPath(
    (Join-Path (Get-Location) $OutputPath)
)
$outputDirectory = Split-Path -Parent $resolvedOutput
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null

$ffmpeg = Get-Command ffmpeg -ErrorAction Stop
$wavePath = Join-Path $outputDirectory "architecture-demo.wav"
if (Test-Path -LiteralPath $wavePath) {
    Remove-Item -LiteralPath $wavePath
}

Add-Type -AssemblyName System.Speech
$synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $synthesizer.SetOutputToWaveFile($wavePath)
    $synthesizer.Speak("architecture diagram")
}
finally {
    $synthesizer.Dispose()
}

& $ffmpeg.Source `
    -y `
    -f lavfi `
    -i "color=c=blue:s=640x360:d=5" `
    -i $wavePath `
    -t 5 `
    -c:v libx264 `
    -pix_fmt yuv420p `
    -c:a aac `
    $resolvedOutput

if ($LASTEXITCODE -ne 0) {
    throw "ffmpeg failed with exit code $LASTEXITCODE"
}
Remove-Item -LiteralPath $wavePath

$size = (Get-Item -LiteralPath $resolvedOutput).Length
if ($size -ge 10MB) {
    throw "Generated fixture exceeds 10 MB: $size bytes"
}

Write-Output $resolvedOutput
