$ErrorActionPreference = 'Stop'
$appDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonPath = Join-Path $appDirectory '.venv\Scripts\python.exe'
$serverPath = Join-Path $appDirectory 'sign_server.py'
$serviceUrl = 'http://127.0.0.1:5000/api/status'
$pageUrl = 'http://127.0.0.1:5000/'
$logDirectory = Join-Path $env:LOCALAPPDATA 'ChatbotGesture'
$logPath = Join-Path $logDirectory 'startup.log'

New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null

Set-Location $appDirectory

function Test-ModelService {
    try {
        $status = Invoke-RestMethod -Uri $serviceUrl -TimeoutSec 3
        return [bool]$status.ready
    }
    catch {
        return $false
    }
}

function Install-StartupShortcut {
    $startupDirectory = [Environment]::GetFolderPath('Startup')
    $shortcutPath = Join-Path $startupDirectory 'Chatbot Gesture Control.lnk'
    $targetPath = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File `"$PSCommandPath`""
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcutExists = Test-Path $shortcutPath
    $targetMatches = $shortcut.TargetPath -ieq $targetPath
    $argumentsMatch = $shortcut.Arguments -ceq $arguments
    $workingDirectoryMatches = $shortcut.WorkingDirectory -ieq $appDirectory
    if ($shortcutExists -and $targetMatches -and $argumentsMatch -and $workingDirectoryMatches) {
        return
    }

    $shortcut.TargetPath = $targetPath
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $appDirectory
    $shortcut.Save()
    Add-Content -Path $logPath -Value "$(Get-Date -Format o) Installed or updated Windows sign-in startup shortcut."
}

try {
    Install-StartupShortcut

    if (-not (Test-Path $pythonPath)) {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if (-not $launcher) {
            throw 'Python 3.13 is required. Install it, then run this launcher again.'
        }
        & py -3.13 -m venv (Join-Path $appDirectory '.venv')
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not create the Python virtual environment.'
        }
    }

    $requirementsPath = Join-Path $appDirectory 'requirements.txt'
    $flaskCheck = & $pythonPath -c "import flask, tensorflow, ultralytics, PIL"
    if ($LASTEXITCODE -ne 0) {
        & $pythonPath -m pip install -r $requirementsPath
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not install the project dependencies.'
        }
    }

    if (-not (Test-ModelService)) {
        $runningServer = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
            Where-Object { $_.CommandLine -like '*sign_server.py*' } |
            Select-Object -First 1

        if (-not $runningServer) {
            Start-Process `
                -FilePath $pythonPath `
                -ArgumentList 'sign_server.py' `
                -WorkingDirectory $appDirectory `
                -WindowStyle Minimized
        }

        $serviceReady = $false
        for ($attempt = 0; $attempt -lt 180; $attempt++) {
            Start-Sleep -Seconds 2
            if (Test-ModelService) {
                $serviceReady = $true
                break
            }
        }

        if (-not $serviceReady) {
            throw 'The sign server did not become ready within six minutes.'
        }
    }

    Start-Process $pageUrl
    Add-Content -Path $logPath -Value "$(Get-Date -Format o) Chatbot gesture service and browser started."
}
catch {
    Add-Content -Path $logPath -Value "$(Get-Date -Format o) $($_.Exception.Message)"
    throw
}
