# Reentrena partes (M2) y/o danos (M3) con los datos preprocesados por M1 v2.
#
# Datos (los genera scripts\preprocess_training_data.py):
#   partes: data\processed\partes\{train,val,test}\{img,annotations}   -> mix_10clases.json (Roboflow + HITL, 10 clases)
#   danos:  data\processed\danos\{train,val,test}\{img,annotations}    -> cardd.json (6 clases)
#
# Receta: la misma de los modelos actuales para poder compararlos
#   partes: car_parts/v3_mix  -> 20 epocas, StepLR cada 14, batch 2, lr 0.005, mask AP
#   danos:  damage/v2         -> 12 epocas, StepLR cada 8,  batch 2, lr 0.005, mask AP
# mas lo recomendado para la GPU:
#   * AMP (precision mixta) encendida: es el default del trainer en CUDA.
#   * -Workers 2: carga de datos en paralelo (las imagenes Full HD cuestan CPU al decodificar).
#   * Registro de uso de GPU (nvidia-smi cada 5 s) en <salida>\gpu_uso.csv y resumen al final:
#     si la GPU esta por debajo de ~80 % el cuello de botella es la carga de datos -> sube -Workers.
#   * -MinSize/-MaxSize opcionales: resolucion dentro del modelo (default torchvision 800/1333,
#     es decir un Full HD entra como ~1333x750). Mas grande = mas detalle y mas memoria.
#     Se guarda en el checkpoint y se aplica igual en inferencia.
# Las imagenes ya estan preprocesadas: NO se pasa --preprocess.
#
# Uso, desde la raiz del proyecto:
#   powershell -ExecutionPolicy Bypass -File scripts\train_m1v2.ps1 -Prueba          # 1 epoca con pocas imagenes
#   powershell -ExecutionPolicy Bypass -File scripts\train_m1v2.ps1                  # partes y luego danos
#   powershell -ExecutionPolicy Bypass -File scripts\train_m1v2.ps1 -Model danos -Workers 4
#   powershell -ExecutionPolicy Bypass -File scripts\train_m1v2.ps1 -Model partes -MinSize 1080 -MaxSize 1920 -BatchSize 1
#   Cualquier flag del trainer al final pasa tal cual, p. ej.:  ... -Model danos --freeze-bn
param(
    [ValidateSet("partes", "danos", "ambos")]
    [string]$Model = "ambos",
    [int]$Workers = 2,
    [int]$BatchSize = 2,
    [int]$MinSize = 0,
    [int]$MaxSize = 0,
    [int]$EpochsPartes = 20,
    [int]$LrStepPartes = 14,
    [int]$EpochsDanos = 12,
    [int]$LrStepDanos = 8,
    [string]$OutputPartes = "models\checkpoints\car_parts\v4_mix_m1v2",
    [string]$OutputDanos = "models\checkpoints\damage\v3_m1v2",
    [switch]$Prueba,
    [switch]$NoWatch,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Extra = @()
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Python = Join-Path $Root "venv_cuda\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "No se encontro $Python (el entorno canonico es venv_cuda)." }

# --- GPU -------------------------------------------------------------------------------------
$gpu = & $Python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
if (-not $gpu) { throw "PyTorch no ve la GPU (torch.cuda.is_available() = False)." }
Write-Host "GPU: $gpu" -ForegroundColor Cyan
$NvidiaSmi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source

# --- Energia -------------------------------------------------------------------------------------
# Un entrenamiento dura horas: sin cargador la bateria no alcanza, y la suspension lo corta.
$battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1
if ($battery -and $battery.BatteryStatus -ne 2) {
    Write-Warning "La laptop esta usando la bateria ($($battery.EstimatedChargeRemaining) %). Conecta el cargador antes de entrenar."
}
# Pide a Windows que no se suspenda mientras este proceso viva (ES_CONTINUOUS | ES_SYSTEM_REQUIRED).
# La pantalla si puede apagarse. No evita que se suspenda al cerrar la tapa ni la que pide otro programa.
Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"

# --- Que entrenar --------------------------------------------------------------------------------
$jobs = @()
if ($Model -in @("partes", "ambos")) {
    $jobs += @{ Name = "partes"; Module = "src.m2_parts.train_masks_mix_m1v2"; Output = $OutputPartes
                Epochs = $EpochsPartes; LrStep = $LrStepPartes; Data = "data\processed\partes"
                Ann = "mix_10clases.json" }
}
if ($Model -in @("danos", "ambos")) {
    $jobs += @{ Name = "danos"; Module = "src.m3_damage.detector.train_m1v2"; Output = $OutputDanos
                Epochs = $EpochsDanos; LrStep = $LrStepDanos; Data = "data\processed\danos"
                Ann = "cardd.json" }
}

# Verificar datos y carpetas de salida ANTES de empezar (un entrenamiento dura horas).
foreach ($job in $jobs) {
    foreach ($split in @("train", "val", "test")) {
        $ann = Join-Path $job.Data "$split\annotations\$($job.Ann)"
        if (-not (Test-Path $ann)) {
            throw "Falta $ann. Corre antes:  venv_cuda\Scripts\python scripts\preprocess_training_data.py"
        }
    }
    if ($Prueba) {
        $job.Output = "models\checkpoints\_prueba_m1v2_$($job.Name)"
        if (Test-Path $job.Output) { Remove-Item -Recurse -Force $job.Output }
    } elseif (Test-Path (Join-Path $job.Output "best_model.pth")) {
        throw "$($job.Output) ya tiene un best_model.pth. Reentrenar ahi lo sobrescribe: usa otra carpeta (-OutputPartes / -OutputDanos)."
    }
}

$dirty = git status --porcelain --untracked-files=no
if ($dirty) { Write-Warning "Hay cambios sin commitear; run_info.json registrara dirty=true." }

# --- Entrenar ------------------------------------------------------------------------------------
[void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)
Write-Host "Suspension automatica de Windows bloqueada mientras entrena." -ForegroundColor Cyan
try {
foreach ($job in $jobs) {
    $output = $job.Output
    New-Item -ItemType Directory -Force $output | Out-Null
    $trainArgs = @("--epochs", $job.Epochs, "--lr-step-size", $job.LrStep, "--batch-size", $BatchSize,
                   "--lr", "0.005", "--select-by", "segm", "--workers", $Workers, "--output", $output)
    if ($MinSize -gt 0) { $trainArgs += @("--min-size", $MinSize) }
    if ($MaxSize -gt 0) { $trainArgs += @("--max-size", $MaxSize) }
    if ($Prueba) { $trainArgs = @("--epochs", "1", "--batch-size", $BatchSize, "--workers", $Workers,
                                  "--select-by", "segm", "--output", $output,
                                  "--max-train-images", "16", "--max-val-images", "8") }
    $trainArgs += $Extra

    Write-Host "`n=== Entrenando $($job.Name) -> $output ===" -ForegroundColor Cyan
    Write-Host "$Python -m $($job.Module) $($trainArgs -join ' ')"

    if (-not $NoWatch -and -not $Prueba) {
        $watch = "Set-Location '$Root'; & '$Python' -m src.detection_common.watch '$output'"
        Start-Process powershell -ArgumentList "-NoExit", "-Command", $watch
    }
    $smi = $null
    $gpuLog = Join-Path $output "gpu_uso.csv"
    # Una medicion cada 5 s, escrita al archivo en el momento (nvidia-smi -f guarda en buffer
    # y lo pierde si se detiene a la fuerza). Columnas: hora, uso GPU %, memoria GPU usada,
    # memoria GPU total (MiB), memoria comprometida libre del sistema (GB, RAM + paginacion).
    if ($NvidiaSmi) {
        if (Test-Path $gpuLog) { Remove-Item $gpuLog }
        $smi = Start-Job -ArgumentList $NvidiaSmi, (Join-Path $Root $gpuLog) -ScriptBlock {
            param($exe, $log)
            while ($true) {
                $gpu = & $exe --query-gpu=timestamp,utilization.gpu,memory.used,memory.total `
                    --format=csv,noheader,nounits | Select-Object -First 1
                $free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 1)
                Add-Content -Path $log -Value "$gpu, $free"
                Start-Sleep -Seconds 5
            }
        }
    }
    $start = Get-Date
    try {
        & $Python -m $job.Module @trainArgs
        $code = $LASTEXITCODE
    } finally {
        if ($smi) { Stop-Job $smi; Remove-Job $smi -Force }
    }
    $hours = [math]::Round(((Get-Date) - $start).TotalHours, 2)

    # Resumen del uso de GPU
    if (Test-Path $gpuLog) {
        $rows = Get-Content $gpuLog | Where-Object { $_ -match "," } | ForEach-Object {
            $c = $_.Split(","); [pscustomobject]@{ Util = [double]$c[1]; Mem = [double]$c[2]; Total = [double]$c[3]
                                                   Free = [double]$c[4] } }
        if ($rows) {
            $util = [math]::Round(($rows | Measure-Object Util -Average).Average, 1)
            $mem = ($rows | Measure-Object Mem -Maximum).Maximum
            $total = $rows[0].Total
            $free = ($rows | Measure-Object Free -Minimum).Minimum
            Write-Host "GPU ($($job.Name)): uso medio $util %, memoria maxima $mem / $total MiB, $hours h" -ForegroundColor Cyan
            Write-Host "Sistema: memoria comprometida libre minima $free GB" -ForegroundColor Cyan
            if ($free -lt 3) {
                Write-Warning "La memoria del sistema estuvo casi agotada: baja -Workers o cierra WSL (wsl --shutdown)."
            }
            if ($util -lt 80) {
                Write-Warning "La GPU estuvo por debajo de 80 %: la carga de datos la frena. Prueba con -Workers $($Workers + 2)."
            }
            if ($mem -gt 0.95 * $total) {
                Write-Warning "La memoria de la GPU estuvo al limite: si fallo por memoria, baja -BatchSize o -MinSize."
            }
        }
    }
    if ($code -ne 0) { throw "El entrenamiento de $($job.Name) termino con codigo $code." }
}
} finally {
    [void][Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS)
}
Write-Host "`nListo." -ForegroundColor Green
