#requires -Version 7.0
[CmdletBinding()]
param([string]$Results=(Join-Path $PSScriptRoot 'results'),[switch]$Json)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'

$ref=$null
$report=foreach($id in 'g229-fresh','g229-warm','freshA','warmA','legacy','freshB','warmB','warmC','warmD'){
    $y=Get-Content -LiteralPath (Join-Path $Results "long230-$id.jsonl") -Raw -Encoding utf8|ConvertFrom-Json
    $new=$id -like '*fresh*'
    $write=if($new){614}else{0}
    if(!$y.power_start.ac -or !$y.power_end.ac -or !$y.windows_high_qos -or
        $y.gpu.failed -or $y.gpu.prefix_retired -or $y.gpu.graph.layers -ne 40 -or
        $y.input -ne 631 -or $y.input_ids.Count -ne 631 -or $y.generated -ne 4 -or
        $y.token_ids.Count -ne 4 -or $y.answer -cne '4831' -or $y.stop -cne 'eos' -or
        $y.cache_read_tokens -ne (614-$write) -or $y.cache_written_tokens -ne $write -or
        $y.open_s -le 0 -or $y.total_s -le $y.ttft_s){throw "Неполный запуск $id"}
    if($id -like 'fresh*' -and $y.graph_prefix_tokens -ne 614){throw "Граница префикса $id"}
    if(!$ref){$ref=$y}
    foreach($key in 'input_ids','token_ids','answer','stop'){
        if(($ref.$key -join ',') -cne ($y.$key -join ',')){throw "Расхождение $key в $id"}
    }
    [pscustomobject][ordered]@{
        Run=$id; Write=$write; Read=$y.cache_read_tokens; Input=$y.input; Output=$y.generated
        Open=[Math]::Round($y.open_s,4); First=[Math]::Round($y.open_s+$y.ttft_s,4)
        Full=[Math]::Round($y.open_s+$y.total_s,4); Answer=$y.answer
    }
}
if($Json){$report|ConvertTo-Json}else{$report|Format-Table -AutoSize}
