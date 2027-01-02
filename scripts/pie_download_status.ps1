# Live status of the PIE download (set01, set02, set05). Updates every 3 seconds; close any time,
# the download itself keeps running in the background.
$ErrorActionPreference = "SilentlyContinue"
$root = Join-Path $PSScriptRoot "..\data\raw\pie"
$base = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips"
$Host.UI.RawUI.WindowTitle = "PIE download - live status"

Write-Host "Reading file sizes from the server..." -ForegroundColor Cyan
$files = @()
foreach ($s in 'set01', 'set02', 'set05') {
    $html = (curl.exe -sL "$base/$s/") -join "`n"
    foreach ($m in [regex]::Matches($html, 'href="(video_\d+\.mp4)"')) {
        $f = $m.Groups[1].Value
        $len = [int64](((curl.exe -sI "$base/$s/$f") | Select-String 'Content-Length: (\d+)').Matches[0].Groups[1].Value)
        $files += [pscustomobject]@{ Set = $s; Name = $f; Total = $len; Path = Join-Path $root "clips\$s\$f" }
    }
}
$grand = ($files | Measure-Object Total -Sum).Sum
$prev = $null; $prevT = Get-Date; $speeds = New-Object System.Collections.Generic.List[double]

while ($true) {
    $done = 0
    $lines = foreach ($f in $files) {
        $have = if (Test-Path $f.Path) { (Get-Item $f.Path).Length } else { 0 }
        $done += $have
        $pct = if ($f.Total) { 100 * $have / $f.Total } else { 0 }
        $mark = if ($have -ge $f.Total) { "done   " } elseif ($have -gt 0) { "loading" } else { "waiting" }
        "{0}  {1}/{2}  {3,7:N0} / {4,7:N0} MB  {5,5:N1}%" -f $mark, $f.Set, $f.Name, ($have / 1MB), ($f.Total / 1MB), $pct
    }
    $now = Get-Date
    if ($prev -ne $null) {
        $sp = ($done - $prev) / [math]::Max(($now - $prevT).TotalSeconds, 0.1) / 1MB
        $speeds.Add($sp); if ($speeds.Count -gt 10) { $speeds.RemoveAt(0) }
    }
    $prev = $done; $prevT = $now
    $avg = if ($speeds.Count) { ($speeds | Measure-Object -Average).Average } else { 0 }
    $left = ($grand - $done) / 1MB
    $eta = if ($avg -gt 0.05) { [timespan]::FromSeconds($left / $avg).ToString("hh\:mm\:ss") } else { "--:--:--" }
    $pctAll = 100 * $done / $grand
    $bar = ("#" * [int]($pctAll / 2.5)).PadRight(40, '.')

    Clear-Host
    Write-Host "PIE download (training sets 01, 02, 05)   set03 = held-out test, NOT downloaded" -ForegroundColor Cyan
    Write-Host ""
    Write-Host ("[{0}] {1:N1}%" -f $bar, $pctAll) -ForegroundColor Green
    Write-Host ("{0:N2} of {1:N2} GB   speed {2:N2} MB/s   time left {3}" -f ($done / 1GB), ($grand / 1GB), $avg, $eta)
    Write-Host ""
    $lines | ForEach-Object { Write-Host $_ }
    Write-Host ""
    $log = Join-Path $root "download_log.txt"
    if (Select-String -Path $log -Pattern '^DONE' -Quiet) {
        Write-Host "All files downloaded. This window closes in 60 seconds." -ForegroundColor Green
        Start-Sleep 60; break
    }
    if (-not (Get-Process curl)) { Write-Host "Note: no curl process running right now (between files or stopped)." -ForegroundColor Yellow }
    Write-Host "Updated $(Get-Date -Format HH:mm:ss). Close this window any time; the download keeps running." -ForegroundColor DarkGray
    Start-Sleep 3
}
