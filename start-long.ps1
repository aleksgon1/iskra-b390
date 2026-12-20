#requires -Version 7.0
# Iskra Long g231, Qwen4 UD-IQ4_XS, Intel Arc B390.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateNotNullOrEmpty()][string]$Document,
    [string]$Cache,
    [string]$Question,
    [switch]$Resident,
    [string]$QuestionsFile,
    [switch]$G230,
    [ValidateSet('auto','lookup','adaptive','both','off')][string]$Speculation='auto',
    [ValidateRange(0,64)][int]$PreloadExperts=0,
    [switch]$ArcQsa,
    [ValidateRange(4096,262144)][int]$Context=262144,
    [ValidateRange(1,262144)][int]$Tokens=1024,
    [ValidateRange(2,20)][int]$Layers=16,
    [ValidateSet('direct','buffered','mapped')][string]$ReadMode='buffered',
    [switch]$NoReadAhead,
    [switch]$SystemQoS,
    [switch]$G229,
    [switch]$G227,
    [switch]$Baseline,
    [switch]$Shared,
    [switch]$Serial,
    [switch]$Classic,
    [switch]$Benchmark
)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'
$dist=$PSScriptRoot
$exe=Join-Path $dist 'dist/long231.exe'
$shader=Join-Path $dist 'dist/kernels'
if(!(Test-Path -LiteralPath $exe -PathType Leaf) -or !(Test-Path -LiteralPath "$dist/build.json" -PathType Leaf)){
    throw 'Сначала запустите ./build.ps1 или распакуйте готовую сборку из GitHub Releases.'
}
$digest=& "$dist/check-build.ps1" -FilesOnly
$requireCache='0'
if($PSBoundParameters.ContainsKey('Question') -and [string]::IsNullOrWhiteSpace($Question)){
    throw 'Укажите непустой вопрос или опустите -Question для диалога.'
}
if($PSBoundParameters.ContainsKey('QuestionsFile')){
    $Resident=$true
    $setFile=Get-Item -LiteralPath $QuestionsFile
    if($setFile -isnot [IO.FileInfo] -or !$setFile.Length){throw 'Нужен непустой файл вопросов UTF-8.'}
    $QuestionsFile=$setFile.FullName
}
if($Resident -and $PSBoundParameters.ContainsKey('Question')){throw 'В режиме -Resident задайте вопросы в консоли или через -QuestionsFile.'}
if($PreloadExperts -and ($Shared -or $ReadMode -ne 'buffered')){throw 'Для предзагрузки нужны отдельные банки и -ReadMode buffered.'}
if(($G230 -or $G229 -or $G227 -or $Baseline) -and ($PreloadExperts -or $ArcQsa -or $PSBoundParameters.ContainsKey('Speculation'))){
    throw 'Запускайте экспериментальные режимы отдельно от контрольного профиля.'
}
if($Benchmark -and !$Resident -and !$Question){throw 'Для замера укажите -Question или -Resident.'}
if($Tokens -ge $Context){throw 'Оставьте в окне место для документа и вопроса.'}
$doc=Get-Item -LiteralPath $Document -Force
if($doc -isnot [IO.FileInfo] -or !$doc.Length){throw 'Нужен непустой файл документа UTF-8.'}
$Document=$doc.FullName
if($PSBoundParameters.ContainsKey('Cache')){
    if([string]::IsNullOrWhiteSpace($Cache)){throw 'Укажите отдельный файл для кэша.'}
    $Cache=[IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Cache))
    $leaf=[IO.Path]::GetFileName($Cache)
    if([string]::Equals($Cache,$Document,[StringComparison]::OrdinalIgnoreCase) -or
        !$leaf -or $leaf.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
        $leaf.TrimEnd(' ','.') -cne $leaf -or ![IO.Directory]::Exists([IO.Path]::GetDirectoryName($Cache))){
        throw 'Кэш должен быть отдельным файлом в существующей папке.'
    }
    # The engine creates a missing snapshot atomically without replacement.
    # Never pass an unrelated existing file or a link as the cache.
    if(Test-Path -LiteralPath $Cache){
        $requireCache='1'
        $item=Get-Item -LiteralPath $Cache -Force
        if($item -isnot [IO.FileInfo] -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){
            throw 'Для кэша нужен обычный файл.'
        }
        $header=[byte[]]::new(8)
        $source=[IO.File]::OpenRead($Cache)
        try{
            if($source.Read($header,0,8) -ne 8 -or [BitConverter]::ToString($header) -cne '49-53-4B-52-41-00-01-00'){
                throw 'В указанном файле нет кэша Iskra. Выберите другой путь.'
            }
        }finally{$source.Dispose()}
    }
}

if($Baseline){$ReadMode='mapped';$Shared=$true;$Serial=$true;$Classic=$true;$NoReadAhead=$true}
$fast= !$G227 -and !$Baseline
$new=$fast -and !$G229 -and !$G230
if($Speculation -eq 'auto'){$Speculation=if($Tokens -le 48){'lookup'}else{'off'}}
$settings=@{
    ISKRA_GPU231=if($new -and $ArcQsa){'1'}else{'0'}
    ISKRA_PREDICT231=if($new -and $PreloadExperts){'1'}else{'0'}
    ISKRA_PRIME231=[string]$PreloadExperts
    ISKRA_SPEC231=if($new){@{lookup='2';adaptive='3';both='1';off='0'}[$Speculation]}else{'0'}
    ISKRA_DENSE230=if($fast -and !$G229){'1'}else{'0'}
    ISKRA_QOS229=if($fast -and !$SystemQoS){'1'}else{'0'}
    ISKRA_OPEN228=if($fast -and !$NoReadAhead){'1'}else{'0'}
    ISKRA_SELECT228=if($fast){'1'}else{'0'}
    ISKRA_MTP228=if($fast){'1'}else{'0'}
    ISKRA_FUSE229=if($fast){'1'}else{'0'}
    ISKRA_SPLIT229=if($fast){'1'}else{'0'}
    ISKRA_AHEAD227=if($NoReadAhead){'0'}else{'1'}
    ISKRA_RESTORE224=$null
    ISKRA_LONG224='1'
    ISKRA_IO226=if($ReadMode -eq 'mapped'){'0'}else{'1'}
    ISKRA_UNBUFFERED226=if($ReadMode -eq 'direct'){'1'}else{'0'}
    ISKRA_BANKS225=if($Shared){'0'}else{'1'}
    ISKRA_CACHE190='heat'
    ISKRA_PIPE224=if($Serial){'0'}else{'1'}
    ISKRA_QSA224=if($Classic){'0'}else{'1'}
    ISKRA_TILE16=$null
    ISKRA_BF_ROUTER=$null
    OCAK_CPU_Q8=$null
    ISKRA_REQUIRE_CACHE=$requireCache
    ISKRA_VERIFIED_KERNELS=$digest
    ISKRA_DOCUMENT_GRAPH='1'
    ISKRA_SPARSE_STREAM='1'
    ISKRA_STREAM_LAYERS=[string]$Layers
    ISKRA_STREAM_PREFILL='1'
    ISKRA_RELEASE_PAGES='1'
    ISKRA_IQ_ALIGN=$null
    ISKRA_SPARSE_SKIP_HEAD='1'
    ISKRA_BATCH_QSA='1'
    ISKRA_SPARSE_PROGRESS='1'
    ISKRA_KV_STRIPE='0'
    ISKRA_PARALLEL_QSA='1'
    ISKRA_SHADER_DIR=$shader
    ISKRA_SHADER=$null
    ISKRA_WEAVE_DOWN='1'
    ISKRA_DRAFT_WG='256'
    ISKRA_TILE_TEST='ppp-ppp-ppp-cpp-pcp-ccc-ccc'
    ISKRA_TILE_PAIRS='0'
    ISKRA_WIDE_GATE='full'
    ISKRA_WIDE_DOWN='1'
    ISKRA_TUNED='on'
    ISKRA_BATCH_EMBED='1'
    ISKRA_COMPILE_THREADS='4'
    ISKRA_LAST_HEAD='1'
    ISKRA_SHORT_KERNELS='q5,q6,q8x4,hc,mix6,wide8,trigate,fourgate'
    ISKRA_FILE_READ_MIB='8'
    ISKRA_STAGED='1'
    ISKRA_KV_SIMD='1'
    ISKRA_GRAPH_PREFIX='1'
    ISKRA_SPARSE_GRAPH='1'
    ISKRA_SPARSE_MTP='1'
    ISKRA_SPARSE_TRIM_EMBED='1'
    ISKRA_SPARSE_PREFILL='1'
    ISKRA_PREPARE_DRAFT='0'
    ISKRA_STREAM_DRAFT='auto'
    ISKRA_PREPARE_RANK='0'
    ISKRA_DRAFT_SCREEN=$null
    ISKRA_SCREEN=$null
    ISKRA_COMPARE_DRAFT=$null
    ISKRA_AB=$null
}
$old=@{}
try{
    foreach($key in $settings.Keys){
        $old[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,($settings[$key] ?? [System.Management.Automation.Language.NullString]::Value),'Process')
    }
    $opt=@('--b390','chat','--ctx',$Context,'--chunk',64,'--threads',12,'--effort','off','--document',$Document,'-n',$Tokens)
    if($Cache){$opt+=@('--prefix-cache',$Cache)}
    if($Question){$opt+=@("--prompt=$Question")}
    if($Resident){$opt+='--resident'}
    if($QuestionsFile){
        if($Benchmark){Get-Content -LiteralPath $QuestionsFile -Encoding utf8 | & $exe bench @opt --token-ids}
        else{Get-Content -LiteralPath $QuestionsFile -Encoding utf8 | & $exe chat @opt}
    }elseif($Benchmark){& $exe bench @opt --token-ids}else{& $exe chat @opt}
    if($LASTEXITCODE){throw "Ошибка Iskra-Long-g231, код $LASTEXITCODE"}
}finally{
    foreach($key in $old.Keys){
        [Environment]::SetEnvironmentVariable($key,($old[$key] ?? [System.Management.Automation.Language.NullString]::Value),'Process')
    }
}
