<#
.SYNOPSIS
    Non-destructive dry-run cleanup script for stale local v2.0 TabBench-Bio artifacts.

.DESCRIPTION
    By default, prints the stale untracked directories that would be removed and the commands
    to recreate a clean v3.0 local Python environment. Pass -Execute to delete the listed
    untracked directories after verifying the git checkout root, directory-only targets,
    and absence of symlinks/junctions.
#>
[CmdletBinding()]
param(
    [switch]$Execute,
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

$resolvedRoot = (Resolve-Path -LiteralPath $RepoRoot).Path.TrimEnd('\', '/')
if (-not (Test-Path -LiteralPath (Join-Path $resolvedRoot "pyproject.toml")) -or
    -not (Test-Path -LiteralPath (Join-Path $resolvedRoot "src\tabbench_bio\__init__.py"))) {
    throw "Refusing to run: '$resolvedRoot' does not look like a TabBench-Bio checkout."
}

$gitTop = (& git -C $resolvedRoot rev-parse --show-toplevel 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $gitTop) {
    throw "Refusing to run: '$resolvedRoot' is not inside a valid git repository."
}
$resolvedGitTop = (Resolve-Path -LiteralPath $gitTop.Trim()).Path.TrimEnd('\', '/')
if (-not $resolvedRoot.Equals($resolvedGitTop, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to run: '$resolvedRoot' is not the git top-level checkout ('$resolvedGitTop')."
}

$targets = @(
    "AutogluonModels",
    ".venvs",
    ".cache",
    "results",
    ".tmp",
    "website.cache",
    "build",
    "dist"
)

Write-Host "Repository root: $resolvedRoot"
if (-not $Execute) {
    Write-Host "Mode: DRY RUN (no files will be deleted; pass -Execute to remove listed directories)"
} else {
    Write-Host "Mode: EXECUTE (removing verified untracked local v2.0 directories)"
}

# Preflight every target before deleting anything.
$verifiedTargets = @()
foreach ($rel in $targets) {
    $full = [IO.Path]::GetFullPath((Join-Path $resolvedRoot $rel))
    if (-not $full.StartsWith($resolvedRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Target escapes repository root: $full"
    }
    if (-not (Test-Path -LiteralPath $full)) {
        Write-Host "  [absent] $full"
        continue
    }
    $item = Get-Item -LiteralPath $full -Force
    if (-not $item.PSIsContainer) {
        throw "Refusing to delete non-directory file: $full"
    }
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        throw "Refusing to delete symlink/junction target: $full"
    }
    $nestedReparse = Get-ChildItem -LiteralPath $full -Recurse -Force -Attributes ReparsePoint | Select-Object -First 1
    if ($nestedReparse) {
        throw "Refusing to delete directory containing nested symlink/junction: $($nestedReparse.FullName)"
    }
    $tracked = & git -C $resolvedRoot ls-files -- $rel
    if ($LASTEXITCODE -ne 0) {
        throw "git ls-files failed while checking $rel"
    }
    if ($tracked) {
        throw "Refusing to delete git-tracked path: $rel"
    }
    $verifiedTargets += $full
}

foreach ($full in $verifiedTargets) {
    if ($Execute) {
        Remove-Item -LiteralPath $full -Recurse -Force
        Write-Host "  [removed] $full"
    } else {
        Write-Host "  [would remove] $full"
    }
}

Write-Host ""
Write-Host "Fresh v3.0 local environment setup commands (run manually):"
Write-Host "  cd `"$resolvedRoot`""
Write-Host "  uv venv --clear .venv --python 3.13"
Write-Host "  uv pip install --python .venv\Scripts\python.exe -e `".[dev,bio]`""
Write-Host "  # Optional peer model backends (CPU/GPU, no AutoGluon):"
Write-Host "  uv pip install --python .venv\Scripts\python.exe -r environments\standard.txt"
