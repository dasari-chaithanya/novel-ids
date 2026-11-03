# Paper experiment: extra seeds for M1 (Task 1 binary + Task 2 multiclass), same v2 recipe, then each run's
# one-time sealed test. Keeps Windows awake; skips a run whose sealed test already exists, resumes an unfinished one.
param([int[]]$Seeds = @(43, 44, 45, 46))
$ErrorActionPreference = "Continue"
$py  = "D:\AI_projects\cyber\ids-mtran\venv\Scripts\python.exe"
$src = "C:\IDS_task1_binary\ids_v2_framework\src"
$runs = "C:\IDS_task1_binary\ids_v2_framework\runs"
$log = "$runs\paper_m1_seeds.log"
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m"; $line; Add-Content -Path $log -Value $line }
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")
Say "M1 seed runs started: $($Seeds -join ', ')"
foreach ($s in $Seeds) {
  foreach ($t in @(@{task="task1"; dir="task1_binary"; test="ids_v2_sealed_test.py"}, @{task="task2"; dir="task2_multiclass"; test="ids_v2_sealed_test_mc.py"})) {
    $name = "clip_cosine_lr5e4_seed$s"
    $rd = "$runs\$($t.dir)\M1\train_$name"
    if (Test-Path "$rd\sealed_test_report.json") { Say "$($t.task) seed $s already done"; continue }
    while (-not (Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus).PowerOnline) { Say "on battery; waiting for the charger"; Start-Sleep 60 }
    $extra = @(); if (Test-Path "$rd\recovery_latest.pt") { $extra = @("--resume") }
    Say "$($t.task) seed $s training $($extra -join ' ')"
    & $py -u "$src\run_seed.py" $t.task --seed $s --model M1 --run-name $name @extra 2>&1 | Where-Object { $_ -match '^(EPOCH|E\d+ ep|VAL|BEST|STOP|RUN=|Traceback|.*Error)' } | ForEach-Object { Say "  $_" }
    $rep = Get-ChildItem $rd -Filter "report_*.json" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    $reason = if ($rep) { (Get-Content $rep.FullName -Raw | ConvertFrom-Json).stop_reason } else { "none" }
    if ($reason -notmatch '^(epochs_completed|early_stop)') { Say "$($t.task) seed ${s}: training did not finish ($reason); stopping so it can be resumed"; exit 1 }
    Say "$($t.task) seed $s sealed test"
    & $py -u "$src\$($t.test)" --model M1 --run-name $name 2>&1 | Where-Object { $_ -match 'macro_f1|MATCH|REPORT=|Error' } | Select-Object -First 4 | ForEach-Object { Say "  $_" }
  }
}
Say "M1 seed runs finished"
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000000")
