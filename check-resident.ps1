#requires -Version 7.0
[CmdletBinding()]
param([string]$Results=(Join-Path $PSScriptRoot 'results'), [switch]$Json)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Read-IskraRows([string]$name) {
    Get-Content -LiteralPath (Join-Path $Results "$name.jsonl") -Encoding utf8 | ForEach-Object {ConvertFrom-Json $_}
}
function Assert-IskraMatch($y,$ref,[string]$name) {
    if(!$y.power_start.ac -or !$y.power_end.ac -or !$y.windows_high_qos -or
        $y.gpu.failed -or $y.gpu.prefix_retired -or $y.gpu.graph.layers -ne 40 -or
        $y.stop -cne 'eos' -or $y.generated -ne $y.token_ids.Count -or
        $y.input -ne $y.input_ids.Count -or $y.total_s -le $y.ttft_s){throw "Неполный запуск $name"}
    foreach($key in 'input_ids','token_ids','answer','stop'){
        if(($ref.$key -join ',') -cne ($y.$key -join ',')){throw "Расхождение $key в $name"}
    }
    $s=$y.gpu.graph.expert_stream
    $n=if($y.input -gt 200000){20}elseif($name -like 'session-*'){12}else{16}
    if($s.layers -ne 2*$n-1 -or $s.layers+$y.gpu.moe_layers -ne 40 -or
        $y.gpu.weights_mib+$s.pool_mib -ne (18704-416*$n) -or
        $s.io226.loaded -ne $s.misses -or $s.io226.fallback){throw "Бюджет или чтение $name"}
    if($s.PSObject.Properties['predict231']){
        $p=$s.predict231
        if($p.loaded -ne $p.pending+$p.useful+$p.evicted -or $p.loaded -gt $p.per_layer_limit*$s.layers){throw "Предзагрузка $name"}
    }
}
function Get-IskraRow($y,[string]$name) {
    $s=$y.gpu.graph.expert_stream
    [pscustomobject][ordered]@{
        Run=$name; Open=[Math]::Round($y.open_s,4)
        Full=[Math]::Round($y.open_s+$y.total_s,4)
        First=[Math]::Round($y.open_s+$y.ttft_s,4)
        TPS=[Math]::Round(($y.generated-1)/($y.total_s-$y.ttft_s),4)
        Passes=$y.gpu.graph.sparse.passes; Accepted=$y.mtp.accepted; Misses=$s.misses
        Useful=if($s.PSObject.Properties['predict231']){$s.predict231.useful}else{0}
    }
}
$report=foreach($size in '64','256'){
    $ref=Read-IskraRows "long229-$size-fast1"
    $tags=if($size -eq '64'){'ctrlA','adaptA','copyA','copyB','adaptB','ctrlB'}else{'ctrlA','copyA','guessA','guessB','copyB','ctrlB'}
    foreach($tag in $tags){
        $name="$size-$tag"
        $y=Read-IskraRows "long231-$name"
        Assert-IskraMatch $y $ref $name
        if($y.cache_read_tokens -ne $ref.cache_read_tokens -or
           ($tag.StartsWith('guess') -and !$y.gpu.graph.expert_stream.predict231.loaded) -or
           ($tag.StartsWith('adapt') -and !$y.mtp.auto.spec231.verified.Count) -or
           (!$tag.StartsWith('ctrl') -and $y.mtp.prompt231.input -ne $y.input)){throw "Профиль $name"}
        Get-IskraRow $y $name
    }
}
$ref=Read-IskraRows 'long229-256-fast1'
$other=Read-IskraRows 'long229-append-fast1'
# Reconstruct the independent forward-order question from the published
# document prefix (including 14 untiled positions) and the last 34 IDs
# of the g229 forward-order run. Do not use a candidate as its own oracle.
function Get-ForwardReference($doc,$question) {
    [pscustomobject]@{
        input_ids=($doc.input_ids[0..($doc.cache_read_tokens+13)]+$question.input_ids[-34..-1])
        token_ids=$question.token_ids; answer=$question.answer; stop=$question.stop
    }
}
$forward=Get-ForwardReference $ref $other
foreach($mode in 'cpuA','arcA','arcB','cpuB'){
    $rows=@(Read-IskraRows "long231-256-$mode")
    if($rows.Count -ne 3){throw "Число запросов $mode"}
    foreach($i in 0..2){
        $y=$rows[$i]
        $name="$mode-$($i+1)"
        if(!$y.resident -or $y.dialog -or $y.prompt_index -ne $i+1 -or $y.input -ne 262112 -or
           $y.gpu.graph.sparse.prompt_rows -ne 48 -or $y.generated -ne 14 -or
           ($i -eq 0 -and ($y.open_s -le 0 -or $y.cache_read_tokens -ne 262064 -or $y.resident_tokens)) -or
           ($i -ne 0 -and ($y.open_s -ne 0 -or $y.cache_read_tokens -ne 0 -or $y.resident_tokens -ne 262064))){
            throw "Переиспользование документа $name"
        }
        $gpu=$y.gpu.graph.sparse.gpu231
        if($mode.StartsWith('arc') -ne ($gpu.calls -gt 0)){throw "QSA $name"}
        if($i -eq 1){
            if($y.answer -cne '4831 7264 1598' -or ($y.token_ids -join ',') -cne ($other.token_ids -join ',')){throw "Метки $name"}
            Assert-IskraMatch $y $forward $name
        }else{Assert-IskraMatch $y $ref $name}
        $report+=Get-IskraRow $y $name
    }
}

$ref=Read-IskraRows 'long229-64-fast1'
$long=@(Read-IskraRows 'long231-64-session')
if($long.Count -ne 3){throw 'Сеанс 64K'}
foreach($i in 0..2){
    $y=$long[$i]
    $name="session-$($i+1)"
    if(!$y.resident -or $y.dialog -or $y.prompt_index -ne $i+1 -or
        ($i -eq 0 -and ($y.cache_read_tokens -ne 65488 -or $y.resident_tokens -or $y.open_s -le 0)) -or
        ($i -ne 0 -and ($y.resident_tokens -ne 65488 -or $y.cache_read_tokens -or $y.open_s -ne 0))){throw "Граница $name"}
    if($i -eq 1){
        if($y.input -ne 65536 -or $y.answer -cne '4831 7264 1598' -or
           ($y.token_ids -join ',') -cne ($other.token_ids -join ',') -or
           ($y.input_ids[0..65487] -join ',') -cne ($ref.input_ids[0..65487] -join ',')){throw 'Короткий ответ на 64K'}
        Assert-IskraMatch $y (Get-ForwardReference $ref $other) $name
    }else{Assert-IskraMatch $y $ref $name}
    $report+=Get-IskraRow $y $name
}
if($Json){$report|ConvertTo-Json}else{$report|Format-Table -AutoSize}
