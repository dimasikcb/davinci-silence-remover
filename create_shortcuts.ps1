$wsh = New-Object -ComObject WScript.Shell

$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop 'Silence Remover AI.lnk'
$sc = $wsh.CreateShortcut($lnkPath)
$sc.TargetPath = 'C:\Users\admin\AppData\Local\Programs\Python\Python313\pythonw.exe'
$sc.Arguments = '"C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover\src\main.py"'
$sc.WorkingDirectory = 'C:\Users\admin\.gemini\antigravity\scratch\davinci-silence-remover'
$sc.IconLocation = 'C:\Program Files\Blackmagic Design\DaVinci Resolve\Resolve.exe,0'
$sc.Description = 'DaVinci Resolve Silence Remover AI'
$sc.Save()
Write-Host "Desktop shortcut created at: $lnkPath"

# Clean up any leftover startup shortcut
$startup = [Environment]::GetFolderPath('Startup')
$startLnk = Join-Path $startup 'SilenceRemover_AutoStart.lnk'
if (Test-Path $startLnk) {
    Remove-Item $startLnk -Force
    Write-Host "Old startup shortcut removed."
}
