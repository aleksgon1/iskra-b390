#requires -Version 7.0
[CmdletBinding()]
param([string]$Results=(Join-Path $PSScriptRoot 'results'),[switch]$Json)
Set-StrictMode -Version Latest
$ErrorActionPreference='Stop'

# All runs must match the published g227 input, full generated sequence and EOS.
$report=foreach($size in '64','256','append'){
    $refName=if($size -eq 'append'){'pipe'}else{'newA'}
    $ref=Get-Content -LiteralPath (Join-Path $Results "long227-$size-$refName.jsonl") -Raw -Encoding utf8|ConvertFrom-Json
    $count=@{'64'=65589;'256'=262112;'append'=66016}[$size]
    $generated=if($size -eq '64'){329}else{14}
    $cached=if($size -eq '256'){262064}else{65488}
    $n=if($size -eq '256'){16}else{12}
    $runs=@('prevA','newA','newB','prevB','old1','fast1','fast2','old2')
    foreach($trial in $runs){
        $id="$size-$trial"
        $y=Get-Content -LiteralPath (Join-Path $Results "long229-$id.jsonl") -Raw -Encoding utf8|ConvertFrom-Json
        $g=$y.gpu.graph
        $s=$g.expert_stream
        $fast=$trial -match '^(new|fast)'
        if(!$y.power_start.ac -or !$y.power_end.ac -or $y.gpu.failed -or $y.gpu.prefix_retired -or
            $g.layers -ne 40 -or $y.stop -cne 'eos' -or $y.input_ids.Count -ne $count -or
            $y.input -ne $count -or $y.cache_read_tokens -ne $cached -or $y.generated -ne $generated -or
            $y.token_ids.Count -ne $generated -or $y.total_s -le $y.ttft_s -or
            $g.sparse.prompt_rows -ne ($count-$cached)){throw "Неполный запуск $id"}
        foreach($key in 'input_ids','token_ids','answer','stop'){
            if(($ref.$key -join ',') -cne ($y.$key -join ',')){throw "Расхождение $key в $id"}
        }
        $budget=$y.gpu.weights_mib+$s.pool_mib
        if($s.layers -ne (2*$n-1) -or $s.banks198 -ne $s.layers -or $y.gpu.moe_layers+$s.layers -ne 40 -or
            $budget -ne (18496-416*$n+208) -or $s.io226.loaded -ne $s.misses -or
            $s.io226.fallback -ne 0){throw "Бюджет или чтение $id"}
        if($g.sparse.fuse_rows229 -ne $fast -or $s.io226.split229 -ne $fast -or
            ($fast -and ($y.mtp.auto.sparse228.mode -ne 1 -or $y.cache_background_s -le 0))){throw "Режим $id"}
        if($trial -match '[12]$' -and $y.windows_high_qos -ne $fast){throw "HighQoS $id"}
        if($size -eq 'append' -and $g.sparse.pipeline224.rows -ne 480){throw "Нет пар $id"}
        [pscustomobject][ordered]@{
            Run=$id; Input=$count; Cached=$cached; Output=$generated; BudgetMiB=$budget
            Open=[Math]::Round($y.open_s,4); First=[Math]::Round($y.open_s+$y.ttft_s,4)
            Full=[Math]::Round($y.open_s+$y.total_s,4); TPS=[Math]::Round(($generated-1)/($y.total_s-$y.ttft_s),4)
            Prefill=[Math]::Round($y.prefill_tps,3)
        }
    }
}
if($Json){$report|ConvertTo-Json}else{$report|Format-Table -AutoSize}
