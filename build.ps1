[CmdletBinding()]
param([switch]$Offline)
$ErrorActionPreference = 'Stop'
$originalPath = $env:Path
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Get-Command cargo.exe -ErrorAction SilentlyContinue)) {
        $stable = Join-Path $env:USERPROFILE '.rustup\toolchains\stable-x86_64-pc-windows-msvc\bin'
        if (-not (Test-Path -LiteralPath (Join-Path $stable 'cargo.exe'))) {
            throw 'Install stable Rust for x86_64-pc-windows-msvc and the MSVC build tools.'
        }
        $env:Path = "$stable;$env:Path"
    }
    $target = $env:CARGO_TARGET_DIR
    if (-not $target) { $target = Join-Path $PSScriptRoot 'target' }
    $flags = @('build', '--release', '--locked', '-j', '4', '--target-dir', $target)
    if ($Offline) { $flags += '--offline' }
    & cargo.exe @flags
    if ($LASTEXITCODE) { throw 'Cargo build failed.' }
    $exe = Join-Path $target 'release\q4-4070.exe'
    & $exe --help | Out-Null
    if ($LASTEXITCODE) { throw 'CLI check failed.' }
    & $exe --version
    if ($LASTEXITCODE) { throw 'Version check failed.' }
    Copy-Item -LiteralPath $exe -Destination (Join-Path $PSScriptRoot 'q4-4070.exe') -Force
    Write-Host 'Built q4-4070.exe. Run .\q4-4070.exe check with your model and runtime.'
} finally {
    $env:Path = $originalPath
    Pop-Location
}
