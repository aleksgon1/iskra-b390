#requires -Version 7.0
[CmdletBinding()]
param([switch]$FilesOnly)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$exe=Join-Path $PSScriptRoot 'dist/long231.exe'
$manifest=Join-Path $PSScriptRoot 'dist/modules.sha256'
$kernels=Join-Path $PSScriptRoot 'dist/kernels'
$build=Get-Content -LiteralPath "$PSScriptRoot/build.json" -Raw -Encoding utf8 | ConvertFrom-Json
if($build.Build -cne 'g231' -or $build.Count -ne 227 -or
   (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -cne $build.Engine -or
   (Get-FileHash -LiteralPath $manifest -Algorithm SHA256).Hash -cne $build.Shader){
    throw 'Версия, хэш программы или хэш списка модулей не совпадает с build.json.'
}
$entries=@(Get-Content -LiteralPath $manifest -Encoding utf8)
$files=@(Get-ChildItem -LiteralPath $kernels -Force)
if($entries.Count -ne 227 -or $files.Count -ne 227){throw 'Сборка g231 должна содержать 227 модулей SPIR-V.'}
$seen=@{}
foreach($entry in $entries){
    if($entry -cnotmatch '^([0-9A-F]{64})  ([A-Za-z0-9_]+\.spv)$'){throw 'Некорректная строка в modules.sha256.'}
    $hash=$Matches[1]
    $name=$Matches[2]
    if($seen.ContainsKey($name)){throw "Повторное имя модуля $name"}
    $seen[$name]=$hash
}
if(!$seen.ContainsKey('main.spv')){throw 'В списке нет main.spv.'}
foreach($file in $files){
    if($file -isnot [IO.FileInfo] -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
       !$seen.ContainsKey($file.Name) -or !$file.Length -or
       (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -cne $seen[$file.Name]){
        throw "Неизвестный или изменённый модуль $($file.Name)"
    }
    $seen.Remove($file.Name)
}
if($seen.Count){throw 'Часть модулей из списка отсутствует.'}
if($FilesOnly){return $build.Shader}

Write-Host "Проверены long231.exe и $($files.Count) модулей SPIR-V."
