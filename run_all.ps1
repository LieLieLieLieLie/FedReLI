param([string]$Python = "python", [string]$Suite = "controlled")
$ErrorActionPreference = "Stop"
$env:PYTHONHASHSEED = "0"
$env:PYTHONPATH = $PSScriptRoot
& $Python "$PSScriptRoot\reproduce.py" --suite $Suite
if ($LASTEXITCODE -ne 0) { throw "Experiment runner failed." }
& $Python "$PSScriptRoot\tools\summarize_runs.py"
if ($LASTEXITCODE -ne 0) { throw "Result summarization failed." }
