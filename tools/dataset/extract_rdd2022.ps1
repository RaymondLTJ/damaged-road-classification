# Extracts RDD2022 train/ data (images + Pascal VOC XMLs) from the figshare archive.
#
# The outer archive holds one nested ZIP per country, so this script processes
# them one at a time: extract nested ZIP -> pull out train/ -> delete nested ZIP.
# Peak extra disk usage is therefore the largest single country (Norway, ~9.9 GB)
# instead of the whole 13.26 GB.
#
# The unlabelled test/ images are deliberately skipped: they have no XML
# annotations and cannot be used for supervised training or evaluation.
#
# Usage: powershell -ExecutionPolicy Bypass -File tools/dataset/extract_rdd2022.ps1

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem

$zipPath = Join-Path $PSScriptRoot '..\..\datasets\rdd2022\RDD2022_released_through_CRDDC2022.zip'
$destRoot = Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..\..\datasets\rdd2022')).Path 'RDD2022'
$zipPath = (Resolve-Path $zipPath).Path

# Nested country archives store paths without the outer RDD2022/ prefix,
# e.g. "Czech/train/images/Czech_000003.jpg".
$trainEntryPattern = '^[^/]+/train/(images|annotations/xmls)/[^/]+$'

function Extract-TrainEntries($archive, $label) {
    $entries = $archive.Entries | Where-Object {
        $_.Name -and (($_.FullName -replace '\\', '/') -match $trainEntryPattern)
    }
    $i = 0
    foreach ($e in $entries) {
        $rel = ($e.FullName -replace '\\', '/')
        $target = Join-Path $destRoot ($rel -replace '/', '\')
        $dir = Split-Path $target -Parent
        if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $target, $true)
        $i++
        if ($i % 5000 -eq 0) { Write-Host "  $label : $i / $($entries.Count)" }
    }
    Write-Host "  $label : extracted $i train files"
    return $i
}

Write-Host "Outer archive: $zipPath"
$outer = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    $nested = @($outer.Entries | Where-Object { $_.Name -like '*.zip' })
    Write-Host "Nested country archives: $($nested.Count)"

    foreach ($n in $nested) {
        $name = [System.IO.Path]::GetFileName($n.FullName)
        Write-Host "Processing $name ..."
        $tmpZip = Join-Path $env:TEMP $name
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($n, $tmpZip, $true)

        $inner = [System.IO.Compression.ZipFile]::OpenRead($tmpZip)
        try {
            $null = Extract-TrainEntries $inner $name
        } finally {
            $inner.Dispose()
        }
        Remove-Item $tmpZip -Force
        Write-Host "  removed temp $name"
    }
} finally {
    $outer.Dispose()
}
Write-Host "Extraction complete."
