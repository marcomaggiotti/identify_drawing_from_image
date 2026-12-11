# Windows version of run.sh: a FreeHand agent on a throw-away copy of this project, in Docker.
# Needs Docker Desktop and Git for Windows.
#
#   powershell -ExecutionPolicy Bypass -File freehand\run.ps1 build
#   powershell -ExecutionPolicy Bypass -File freehand\run.ps1 login anthropic
#   powershell -ExecutionPolicy Bypass -File freehand\run.ps1 tune-diagrams "only the first page"
#
# Same settings as run.sh: FREEHAND_PROVIDER, FREEHAND_MODEL, FREEHAND_ARGS, OPENAI_API_KEY,
# ANTHROPIC_API_KEY, DOCKER, FREEHAND_IMAGE. Results go to freehand\runs\<time>-<task>\.
param([Parameter(Position = 0)][string]$Task, [Parameter(Position = 1, ValueFromRemainingArguments = $true)][string[]]$Extra)
$ErrorActionPreference = "Stop"

$here = $PSScriptRoot
$root = Split-Path $here -Parent
$docker = if ($env:DOCKER) { $env:DOCKER } else { "docker" }
$image = if ($env:FREEHAND_IMAGE) { $env:FREEHAND_IMAGE } else { "drawid-freehand" }
$homeDir = Join-Path $here ".home"

if (-not (Get-Command $docker -ErrorAction SilentlyContinue)) { Write-Error "'$docker' not found: install Docker Desktop." }

function Build-Image { & $docker build -f (Join-Path $here "Dockerfile") -t $image $root; if ($LASTEXITCODE) { exit $LASTEXITCODE } }
function Ensure-Image { & $docker image inspect $image *> $null; if ($LASTEXITCODE) { Build-Image } }
function Q([string]$s) { if ($s -match '[\s"]') { '"' + ($s -replace '"', '\"') + '"' } else { $s } }

$fh = @()
if ($env:FREEHAND_PROVIDER) { $fh += @("--provider", $env:FREEHAND_PROVIDER) }
if ($env:FREEHAND_MODEL) { $fh += @("--model", $env:FREEHAND_MODEL) }
if ($env:FREEHAND_ARGS) { $fh += ($env:FREEHAND_ARGS -split '\s+' | Where-Object { $_ }) }
$keys = @()
foreach ($k in @("OPENAI_API_KEY", "ANTHROPIC_API_KEY")) { if ([Environment]::GetEnvironmentVariable($k)) { $keys += @("-e", $k) } }

if (-not $Task -or $Task -in @("-h", "--help", "help")) {
    Get-Content $PSCommandPath | Select-Object -Skip 1 -First 9 | ForEach-Object { $_ -replace '^# ?', '' }
    "`nTasks:"; Get-ChildItem (Join-Path $here "tasks") -Filter *.md | ForEach-Object { "  " + $_.BaseName }
    exit 0
}
if ($Task -eq "build") { Build-Image; exit 0 }
if ($Task -eq "login") {
    Ensure-Image; New-Item -ItemType Directory -Force $homeDir | Out-Null
    & $docker run --rm -it -v "${homeDir}:/freehand-home" $image login @Extra
    exit $LASTEXITCODE
}

$taskFile = Join-Path $here "tasks\$Task.md"
if (Test-Path $taskFile) { $taskText = Get-Content $taskFile -Raw; $label = $Task } else { $taskText = $Task; $label = "custom" }

Ensure-Image
New-Item -ItemType Directory -Force $homeDir | Out-Null
$run = Join-Path $here ("runs\" + (Get-Date -Format "yyyyMMdd-HHmmss") + "-$label")
$work = Join-Path $run "work"
New-Item -ItemType Directory -Force $work | Out-Null

# 1. a copy of the project as it is now (tracked and new files, not ignored ones, not the runs)
$list = Join-Path $run "files.txt"
$files = git -C $root ls-files -co --exclude-standard | Where-Object { $_ -notmatch '^freehand/(runs|\.home)/' }
[IO.File]::WriteAllLines($list, [string[]]$files)
$tarFile = Join-Path $run "project.tar"
tar -C $root -cf $tarFile -T $list
tar -xf $tarFile -C $work
Remove-Item $tarFile, $list
git -C $work init -q
git -C $work add -A
git -C $work -c user.name=drawid -c user.email=drawid@localhost commit -qm "project as given to the agent"

# 2. the prompt: the briefing, then the task
$prompt = (Get-Content (Join-Path $here "guide.md") -Raw) + "`n# Your task`n`n" + $taskText.Trim() + "`n"
if ($Extra) { $prompt += "`n" + ($Extra -join " ") + "`n" }
$promptFile = Join-Path $run "prompt.md"
[IO.File]::WriteAllText($promptFile, $prompt, (New-Object Text.UTF8Encoding $false))

# 3. the agent, headless, in the container: only the copy is mounted
Write-Host "Running FreeHand on a copy of the project: $run"
$argv = @("run", "--rm", "-i") + $keys + @("-v", "${work}:/work", "-v", "${homeDir}:/freehand-home", $image) + $fh + @("-p", "-")
$p = Start-Process -FilePath $docker -ArgumentList ($argv | ForEach-Object { Q $_ }) -NoNewWindow -Wait -PassThru `
    -RedirectStandardInput $promptFile -RedirectStandardOutput (Join-Path $run "summary.md") -RedirectStandardError (Join-Path $run "activity.log")

# 4. what changed in the code (outputs excluded)
git -C $work add -A
$diff = Join-Path $run "changes.diff"
git -C $work diff --cached HEAD -- . ":(exclude)outputs" | Out-File -Encoding utf8 $diff
if ((Get-Item $diff).Length -lt 4) { Remove-Item $diff }

Write-Host ""
Write-Host "Summary:      $(Join-Path $run 'summary.md')"
Write-Host "Activity:     $(Join-Path $run 'activity.log')"
if (Test-Path (Join-Path $work "outputs\freehand")) { Write-Host "Its outputs:  $(Join-Path $work 'outputs\freehand')" }
if (Test-Path $diff) { Write-Host "Code changes: $diff  (apply with: git apply $diff)" }
exit $p.ExitCode
