$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
$testRoot = Join-Path $env:TEMP (
    "RecallBotV25_isolated_tests_" + [guid]::NewGuid().ToString("N")
)
New-Item -ItemType Directory -Path $testRoot | Out-Null

$bootstrap = @'
import os
from pathlib import Path
import src.config
src.config.CALL_LOG_PATH = Path(os.environ["RECALLBOT_TEST_LOG_PATH"])
'@
Set-Content -LiteralPath (Join-Path $testRoot "sitecustomize.py") `
    -Encoding utf8 -Value $bootstrap

$previousPythonPath = $env:PYTHONPATH
$previousTestLogPath = $env:RECALLBOT_TEST_LOG_PATH
try {
    $env:PYTHONPATH = "$testRoot;$projectRoot"
    $env:RECALLBOT_TEST_LOG_PATH = Join-Path $testRoot "calls.jsonl"
    & $pythonPath -m pytest -q
    $pytestExitCode = $LASTEXITCODE
}
finally {
    if ($null -eq $previousPythonPath) {
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    } else {
        $env:PYTHONPATH = $previousPythonPath
    }
    if ($null -eq $previousTestLogPath) {
        Remove-Item Env:RECALLBOT_TEST_LOG_PATH -ErrorAction SilentlyContinue
    } else {
        $env:RECALLBOT_TEST_LOG_PATH = $previousTestLogPath
    }
}
exit $pytestExitCode
