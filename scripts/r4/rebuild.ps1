# From repository root. Only logs are required for analysis.
$ErrorActionPreference="Stop"
function Invoke-RoundFourAnalysis([string]$program){
    python -B "scripts/r4/$program.py"
    if($LASTEXITCODE -ne 0){throw "$program failed"}
}
Invoke-RoundFourAnalysis analyze
Invoke-RoundFourAnalysis audit
Invoke-RoundFourAnalysis plots
Invoke-RoundFourAnalysis tables
Invoke-RoundFourAnalysis verify
