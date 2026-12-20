#requires -Version 7.0
$ErrorActionPreference='Stop'
$oldRoot=$env:ISKRA_SHADER_SRC
$oldOutput=$env:ISKRA_SHADER_DIR
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $env:ISKRA_SHADER_SRC=Join-Path $PWD 'shaders'
    $env:ISKRA_SHADER_DIR=Join-Path $PWD 'target/rebuilt-kernels'
    cargo +nightly-2026-07-03 run --manifest-path tools/shader-build/Cargo.toml --locked
    if($LASTEXITCODE){throw 'Rust GPU build failed'}
    Write-Host "SPIR-V output in $env:ISKRA_SHADER_DIR"
} finally {
    $env:ISKRA_SHADER_SRC=$oldRoot
    $env:ISKRA_SHADER_DIR=$oldOutput
    Pop-Location
}
