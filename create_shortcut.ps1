# Creates a desktop icon for DataPilot AI. Right-click this file and choose "Run with PowerShell".
param([string]$Destination = [Environment]::GetFolderPath('Desktop'))
$ErrorActionPreference = 'Stop'
$app = $PSScriptRoot
$saved = Join-Path $app 'python_path.txt'
$python = if (Test-Path -LiteralPath $saved) { (Get-Content -LiteralPath $saved -TotalCount 1).Trim() }
          else { (Get-Command python).Source }
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $Destination 'DataPilot AI.lnk'))
# The shortcut starts Python directly, so folder names containing & are not a problem.
$link.TargetPath = $python
$link.Arguments = '-m streamlit run app.py --server.headless false --server.address localhost'
$link.WorkingDirectory = $app
$link.IconLocation = Join-Path $app 'assets\icon.ico'
$link.WindowStyle = 7
$link.Description = 'DataPilot AI'
$link.Save()
"Icon created in $Destination"
