# Generic Task 2 supervisor: starts a multiclass run, keeps Windows awake, auto-resumes after any unexpected stop
# (waiting for the charger if on battery), and runs the one-time sealed test once training ends cleanly.
param([Parameter(Mandatory)][string]$Model, [Parameter(Mandatory)][string]$RunName, [string[]]$Extra = @())
$ErrorActionPreference = "Continue"
$py  = "D:\AI_projects\cyber\ids-mtran\venv\Scripts\python.exe"
$src = "C:\IDS_task1_binary\ids_v2_framework\src"
$run = "C:\IDS_task1_binary\ids_v2_framework\runs\task2_multiclass\$Model\train_$RunName"
New-Item -ItemType Directory -Force -Path (Split-Path $run) | Out-Null
$log = "$run.supervisor.log"
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m"; $line; Add-Content -Path $log -Value $line }
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")
Say "supervisor started for $Model / $RunName; system sleep blocked while training"

function Trainer { Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ids_v2_train_mc' -and $_.CommandLine -match "--run-name $RunName" -and $_.CommandLine -match "--model $Model" } }
function Launch($resume, $n) {
  $a = @("-u", "$src\ids_v2_train_mc.py", "--model", $Model, "--run-name", $RunName) + $Extra
  if ($resume) { $a += "--resume" }
  Start-Process -FilePath $py -ArgumentList $a -RedirectStandardOutput "$run.launch$n.out" -RedirectStandardError "$run.launch$n.err" -WindowStyle Hidden
}
if (-not (Test-Path "$run\recovery_latest.pt")) { Say "starting fresh run"; Launch $false 0 } else { Say "existing checkpoint found; resuming"; Launch $true 0 }
Start-Sleep -Seconds 90
$restarts = 0
while ($true) {
  while (Trainer) { Start-Sleep -Seconds 20 }
  Start-Sleep -Seconds 10
  $rep = Get-ChildItem $run -Filter "report_*.json" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
  $reason = if ($rep) { (Get-Content $rep.FullName -Raw | ConvertFrom-Json).stop_reason } else { "none" }
  if ($reason -match '^(epochs_completed|early_stop)') {
    Say "training finished: $reason"
    if (-not (Test-Path "$run\sealed_test_report.json")) {
      Say "running one-time sealed test"
      & $py -u "$src\ids_v2_sealed_test_mc.py" --model $Model --run-name $RunName 2>&1 | Where-Object { $_ -notmatch 'UserWarning|attn_output' } | ForEach-Object { Say "$_" }
    }
    Say "done"; break
  }
  if ($restarts -ge 8) { Say "stopped after $restarts automatic resumes; last stop reason: $reason"; break }
  if (-not (Test-Path "$run\recovery_latest.pt")) { Say "trainer exited before its first checkpoint; see $run.launch$restarts.err"; break }
  while (-not (Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus).PowerOnline) { Say "on battery; waiting for the charger before resuming"; Start-Sleep -Seconds 60 }
  $restarts++
  Say "trainer not running (last report: $reason); automatic resume #$restarts"
  Launch $true $restarts
  Start-Sleep -Seconds 90
}
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000000")
