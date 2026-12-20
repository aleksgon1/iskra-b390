#requires -Version 7.0
[CmdletBinding()]
param([string]$Results=(Join-Path $PSScriptRoot 'results'),[switch]$Json)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Read-LongRun([string]$Id){
    $p=Join-Path $Results "long227-$Id.jsonl"
    $y=Get-Content -LiteralPath $p -Raw -Encoding utf8|ConvertFrom-Json
    if(!$y.power_start.ac -or !$y.power_end.ac -or $y.gpu.failed -or $y.gpu.prefix_retired -or
        $y.gpu.graph.layers -ne 40 -or $y.stop -cne 'eos' -or $y.input_ids.Count -ne $y.input -or
        $y.token_ids.Count -ne $y.generated -or $y.total_s -le $y.ttft_s -or
        $y.gpu.graph.sparse.prompt_rows -ne ($y.input-$y.cache_read_tokens)){
        throw "Неполный запуск $Id"
    }
    return $y
}
$series=[ordered]@{'64'=@('baseA','newA','newB','baseB');'256'=@('baseA','newA','newB','baseB'); 'append'=@('serial','pipe','pipe2','serial2')}
$report=foreach($size in $series.Keys){
    $inputCount=@{'64'=65589;'256'=262112;'append'=66016}[$size]
    $outCount=if($size -eq '64'){329}else{14}
    $cached=if($size -eq '256'){262064}else{65488}
    $n=if($size -eq '256'){16}else{12}
    $first=$null
    foreach($trial in $series[$size]){
        $id="$size-$trial"
        $y=Read-LongRun $id
        if($y.input -ne $inputCount -or $y.generated -ne $outCount -or $y.cache_read_tokens -ne $cached){throw "Длина $id"}
        if(!$first){$first=$y}
        foreach($k in 'input_ids','token_ids','answer','stop'){
            if(($first.$k -join ',') -cne ($y.$k -join ',')){throw "Расхождение $k в $id"}
        }
        if($size -eq '256' -and $y.answer -cne '1598 7264 4831'){throw "Обратный порядок $id"}
        if($size -eq 'append' -and $y.answer -cne '4831 7264 1598'){throw "Прямой порядок $id"}
        $s=$y.gpu.graph.expert_stream
        $budget=$y.gpu.weights_mib + $s.pool_mib
        $shared=$trial -like 'base*'
        $layers=if($shared){$n}else{2*$n-1}
        if($layers -ne $s.layers -or $y.gpu.moe_layers+$layers -ne 40 -or $budget -ne (18496-416*$n+208)){throw "Бюджет $id"}
        if(!$shared -and ($s.io226.loaded -ne $s.misses -or $s.io226.fallback -ne 0 -or $s.banks198 -ne $layers)){throw "Чтение $id"}
        $paired=if($shared -or $trial -like 'serial*'){0}else{$y.gpu.graph.sparse.pipeline224.rows}
        if($trial -like 'pipe*' -and $paired -ne 480){throw "Нет пар $id"}
        [pscustomobject][ordered]@{
            Run=$id;Input=$y.input;Cached=$cached;Output=$y.generated;Paired=$paired;BudgetMiB=$budget
            Open=[math]::Round($y.open_s,4);CacheIO=[math]::Round($y.cache_io_s,4)
            First=[math]::Round($y.ttft_s,4);Total=[math]::Round($y.total_s,4)
            Full=[math]::Round($y.open_s+$y.total_s,4);TPS=[math]::Round(($y.generated-1)/($y.total_s-$y.ttft_s),4)
            Prefill=[math]::Round($y.prefill_tps,3);Loads=$s.misses;Copy=[math]::Round($s.copy_s,4)
        }
    }
}
if($Json){$report|ConvertTo-Json}else{$report|Format-Table -AutoSize}
