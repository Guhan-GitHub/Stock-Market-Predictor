param(
  [Parameter(ValueFromRemainingArguments = $true)]
  [string[]]$Args
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONPATH = Join-Path $root "src"

if ($Args.Count -eq 0) {
  python -m stock_predictor.cli --help
  exit 0
}

if ($Args[0] -eq "app") {
  python -m streamlit run (Join-Path $root "app\streamlit_app.py")
  exit $LASTEXITCODE
}

python -m stock_predictor.cli @Args
exit $LASTEXITCODE

