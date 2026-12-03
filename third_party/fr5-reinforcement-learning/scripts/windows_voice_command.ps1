param(
    [ValidateSet("listen", "speak")]
    [string]$Mode = "listen",
    [string]$Text = "",
    [int]$WakeTimeoutSeconds = 12,
    [int]$CommandTimeoutSeconds = 12
)

Add-Type -AssemblyName System.Speech

function Write-Result {
    param([string]$Value)
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    Write-Output $Value
}

function From-CodePoints {
    param([int[]]$Points)
    return -join ($Points | ForEach-Object { [char]$_ })
}

if ($Mode -eq "speak") {
    $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $preferredVoices = @("Microsoft Yaoyao", "Microsoft Huihui Desktop", "Microsoft Huihui", "Microsoft Kangkang")
    foreach ($voice in $preferredVoices) {
        try {
            $synth.SelectVoice($voice)
            break
        } catch {
        }
    }
    $synth.Rate = -1
    $synth.Volume = 100
    if ($Text) {
        $synth.Speak($Text)
        Write-Result "SPOKEN:$Text"
    }
    exit 0
}

$culture = New-Object System.Globalization.CultureInfo("zh-CN")
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine($culture)
$engine.SetInputToDefaultAudioDevice()

$wakeChoices = New-Object System.Speech.Recognition.Choices
$wakeChoices.Add((From-CodePoints @(0x4f60, 0x597d, 0x8d3e, 0x7ef4, 0x65af)))
$wakeChoices.Add((From-CodePoints @(0x8d3e, 0x7ef4, 0x65af)))
$wakeBuilder = New-Object System.Speech.Recognition.GrammarBuilder
$wakeBuilder.Culture = $culture
$wakeBuilder.Append($wakeChoices)
$wakeGrammar = New-Object System.Speech.Recognition.Grammar($wakeBuilder)

$commandChoices = New-Object System.Speech.Recognition.Choices
$commandChoices.Add((From-CodePoints @(0x5e2e, 0x6211, 0x62ff, 0x6c34, 0x676f, 0x8fc7, 0x6765)))
$commandChoices.Add((From-CodePoints @(0x5e2e, 0x6211, 0x628a, 0x6c34, 0x676f, 0x62ff, 0x8fc7, 0x6765)))
$commandChoices.Add((From-CodePoints @(0x62ff, 0x6c34, 0x676f, 0x8fc7, 0x6765)))
$commandChoices.Add((From-CodePoints @(0x62ff, 0x676f, 0x5b50, 0x8fc7, 0x6765)))
$commandChoices.Add((From-CodePoints @(0x628a, 0x676f, 0x5b50, 0x62ff, 0x8fc7, 0x6765)))
$commandBuilder = New-Object System.Speech.Recognition.GrammarBuilder
$commandBuilder.Culture = $culture
$commandBuilder.Append($commandChoices)
$commandGrammar = New-Object System.Speech.Recognition.Grammar($commandBuilder)

$fullChoices = New-Object System.Speech.Recognition.Choices
$fullChoices.Add((From-CodePoints @(0x4f60, 0x597d, 0x8d3e, 0x7ef4, 0x65af, 0x5e2e, 0x6211, 0x62ff, 0x6c34, 0x676f, 0x8fc7, 0x6765)))
$fullChoices.Add((From-CodePoints @(0x4f60, 0x597d, 0x8d3e, 0x7ef4, 0x65af, 0x5e2e, 0x6211, 0x628a, 0x6c34, 0x676f, 0x62ff, 0x8fc7, 0x6765)))
$fullChoices.Add((From-CodePoints @(0x8d3e, 0x7ef4, 0x65af, 0x5e2e, 0x6211, 0x62ff, 0x6c34, 0x676f, 0x8fc7, 0x6765)))
$fullChoices.Add((From-CodePoints @(0x8d3e, 0x7ef4, 0x65af, 0x5e2e, 0x6211, 0x628a, 0x6c34, 0x676f, 0x62ff, 0x8fc7, 0x6765)))
$fullBuilder = New-Object System.Speech.Recognition.GrammarBuilder
$fullBuilder.Culture = $culture
$fullBuilder.Append($fullChoices)
$fullGrammar = New-Object System.Speech.Recognition.Grammar($fullBuilder)

$dictationGrammar = New-Object System.Speech.Recognition.DictationGrammar

function Is-PickupText {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($Text)) {
        return $false
    }
    $compact = $Text.Replace(([string][char]0xFF0C), "").Replace(",", "").Replace(([string][char]0x3002), "").Replace(" ", "")
    $hasCup = $compact.Contains((From-CodePoints @(0x6c34, 0x676f))) -or $compact.Contains((From-CodePoints @(0x676f, 0x5b50)))
    $hasTake = $compact.Contains((From-CodePoints @(0x62ff)))
    $hasCome = $compact.Contains((From-CodePoints @(0x8fc7, 0x6765)))
    return $hasCup -and $hasTake -and $hasCome
}

function Emit-RecognizedResult {
    param($Result, [string]$Prefix)
    if ($null -eq $Result) {
        return
    }
    Write-Result ($Prefix + ":" + $Result.Text)
    Write-Result ("CONFIDENCE:" + [Math]::Round($Result.Confidence, 3))
}

try {
    $engine.UnloadAllGrammars()
    $engine.LoadGrammar($fullGrammar)
    $engine.LoadGrammar($wakeGrammar)
    $engine.LoadGrammar($commandGrammar)
    Write-Result "STATE:WAITING_SPEECH"
    $firstResult = $engine.Recognize([TimeSpan]::FromSeconds($WakeTimeoutSeconds))
    if ($null -eq $firstResult) {
        Write-Result "TIMEOUT:SPEECH"
        exit 2
    }

    Emit-RecognizedResult $firstResult "HEARD"
    if (Is-PickupText $firstResult.Text) {
        Write-Result ("COMMAND:" + $firstResult.Text)
        exit 0
    }

    Write-Result ("WAKE:" + $firstResult.Text)
    $engine.UnloadAllGrammars()
    $engine.LoadGrammar($commandGrammar)
    $engine.LoadGrammar($dictationGrammar)
    Write-Result "STATE:WAITING_COMMAND"
    $commandResult = $engine.Recognize([TimeSpan]::FromSeconds($CommandTimeoutSeconds))
    if ($null -eq $commandResult) {
        Write-Result "TIMEOUT:COMMAND"
        exit 3
    }

    Emit-RecognizedResult $commandResult "HEARD"
    Write-Result ("COMMAND:" + $commandResult.Text)
    exit 0
}
catch {
    Write-Result ("ERROR:" + $_.Exception.Message)
    exit 1
}
finally {
    if ($null -ne $engine) {
        $engine.Dispose()
    }
}
