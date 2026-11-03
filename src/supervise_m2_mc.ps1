# Supervisor for M2-multiclass: keeps Windows awake, auto-resumes after any unexpected stop, and runs the
# one-time sealed test once training ends cleanly. Writes its own log next to the run.
$ErrorActionPreference = "Continue"
$py  = "D:\AI_projects\cyber\ids-mtran\venv\Scripts\python.exe"
$src = "C:\IDS_task1_binary\ids_v2_framework\src"
$run = "C:\IDS_task1_binary\ids_v2_framework\runs\task2_multiclass\M2\train_clip_cosine_lr5e4"
$log = Join-Path $run "supervisor.log"
function Say($m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m"; $line; Add-Content -Path $log -Value $line }

# Keep the system from idle-sleeping while this script runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000001")
Say "supervisor started; system sleep blocked while training"

function Trainer { Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'ids_v2_train_mc' -and $_.CommandLine -match '--model M2' } }
$restarts = 0
while ($true) {
  while (Trainer) { Start-Sleep -Seconds 20 }
  Start-Sleep -Seconds 10
  $rep = Get-ChildItem $run -Filter "report_*.json" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
  $reason = if ($rep) { (Get-Content $rep.FullName -Raw | ConvertFrom-Json).stop_reason } else { "none" }
  if ($reason -match '^(epochs_completed|early_stop)') {
    Say "training finished: $reason"
    if (-not (Test-Path (Join-Path $run "sealed_test_report.json"))) {
      Say "running one-time sealed test"
      & $py -u (Join-Path $src "ids_v2_sealed_test_mc.py") --model M2 --run-name clip_cosine_lr5e4 2>&1 | Where-Object { $_ -notmatch 'UserWarning|attn_output' } | ForEach-Object { Say "$_" }
    }
    Say "done"; break
  }
  if ($restarts -ge 8) { Say "stopped after $restarts automatic resumes; last stop reason: $reason"; break }
  while (-not (Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus).PowerOnline) { Say "on battery; waiting for the charger before resuming"; Start-Sleep -Seconds 60 }
  $restarts++
  Say "trainer not running (last report: $reason); automatic resume #$restarts"
  Start-Process -FilePath $py -ArgumentList @("-u", (Join-Path $src "ids_v2_train_mc.py"), "--model", "M2", "--run-name", "clip_cosine_lr5e4", "--resume") `
    -RedirectStandardOutput (Join-Path $run "resume_$restarts.out") -RedirectStandardError (Join-Path $run "resume_$restarts.err") -WindowStyle Hidden
  Start-Sleep -Seconds 60
}
[void][Win32.Power]::SetThreadExecutionState([uint32]"0x80000000")
