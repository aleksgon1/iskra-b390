#requires -Version 7.0
# Isolated B390 QSA score test. The release kernels remain untouched.
[CmdletBinding()]
param([switch]$Benchmark)
$ErrorActionPreference='Stop'
$old=@{}
foreach($name in 'ISKRA_QSA231_OUT','ISKRA_SHADER_DIR','ISKRA_SHADER','ISKRA_GPU231'){
    $old[$name]=[Environment]::GetEnvironmentVariable($name,'Process')
}
Push-Location (Join-Path $PSScriptRoot '..')
try{
    $dst=(New-Item -ItemType Directory -Force -Path target/probe231).FullName
    $env:ISKRA_QSA231_OUT=$dst
    $env:ISKRA_SHADER=$null
    $env:ISKRA_SHADER_DIR=$dst
    Copy-Item -LiteralPath dist/kernels/main.spv -Destination $dst
    $nightly=rustup which --toolchain nightly-2026-07-03 cargo
    if($LASTEXITCODE){throw 'nightly-2026-07-03 must be installed'}
    $path=$env:Path
    try{
        # SpirvBuilder invokes another cargo by name.
        $env:Path="$(Split-Path -Parent $nightly);$path"
        & $nightly run --locked --manifest-path tools/shader-build/Cargo.toml
        if($LASTEXITCODE){throw 'rust-gpu QSA build failed'}
    }finally{$env:Path=$path}
    spirv-val --target-env vulkan1.2 "$dst/qsa_score231.spv"
    if($LASTEXITCODE){throw 'QSA module validation failed'}
    if($Benchmark){
        $env:ISKRA_GPU231='1'
        cargo test --release --locked --bins -- qsa_gpu231_b390 --ignored --nocapture --test-threads=1
        if($LASTEXITCODE){throw 'QSA benchmark failed'}
    }
}finally{
    Pop-Location
    foreach($name in $old.Keys){
        [Environment]::SetEnvironmentVariable($name,($old[$name] ?? [System.Management.Automation.Language.NullString]::Value),'Process')
    }
}
