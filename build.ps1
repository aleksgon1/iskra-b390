#requires -Version 7.0
[CmdletBinding()]
param([switch]$Offline)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    $options=@('build','--release','--locked','--bin','long230','--target-dir',(Join-Path $PSScriptRoot 'target'))
    if($Offline){$options+='--offline'}
    & cargo @options
    if($LASTEXITCODE){throw 'Не удалось собрать long230.exe.'}
    $list=Join-Path $PSScriptRoot 'dist/modules.sha256'
    $shader=(Get-FileHash -LiteralPath $list -Algorithm SHA256).Hash
    if($shader -cne 'E1BEB46F257DD8B6C1DAA29AC42ACF8D130B82AC7C1AD3A5053C1910632CD552'){
        throw 'Нужен исходный список модулей версии g230.'
    }
    Copy-Item -LiteralPath './target/release/long230.exe' -Destination './dist/long230.exe'
    [ordered]@{
        Build='g230'
        Count=227
        Engine=(Get-FileHash -LiteralPath './dist/long230.exe' -Algorithm SHA256).Hash
        Shader=$shader
    }|ConvertTo-Json|Set-Content -LiteralPath './build.json' -Encoding utf8NoBOM
    & ./check-build.ps1
} finally {
    Pop-Location
}
