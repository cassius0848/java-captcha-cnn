param(
    [ValidateSet('demo','train','evaluate','check')][string]$Mode = 'demo',
    [int]$Epochs = 12,
    [int]$Samples = 12000
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ($env:JAVA_HOME -and (Test-Path (Join-Path $env:JAVA_HOME 'bin\javac.exe'))) {
        $java = Join-Path $env:JAVA_HOME 'bin\java.exe'
        $env:PATH = (Join-Path $env:JAVA_HOME 'bin') + ';' + $env:PATH
    } else {
        $compiler = Get-Command javac -ErrorAction SilentlyContinue
        if (-not $compiler) { throw 'Set JAVA_HOME to a JDK 17+ installation (not a JRE), or run Main.java from your IDE.' }
        $env:JAVA_HOME = Split-Path (Split-Path $compiler.Source)
        $java = Join-Path $env:JAVA_HOME 'bin\java.exe'
    }
    $env:OMP_NUM_THREADS = '4'
    $env:OPENBLAS_NUM_THREADS = '4'
    & mvn -B compile dependency:build-classpath '-Dmdep.outputFile=target/classpath.txt'
    if ($LASTEXITCODE -ne 0) { throw 'Maven build failed.' }
    $classpath = 'target/classes;' + (Get-Content 'target/classpath.txt' -Raw).Trim()
    $mainClass = switch ($Mode) {
        'demo' { 'edu.captcha.Main' }
        'train' { 'edu.captcha.TrainMain' }
        'evaluate' { 'edu.captcha.TrainMain' }
        'check' { 'edu.captcha.SelfTest' }
    }
    $javaArguments = @('-Xmx2g', '-Dfile.encoding=UTF-8', '-cp', $classpath, $mainClass)
    if ($Mode -eq 'train') { $javaArguments += @("$Epochs", "$Samples") }
    if ($Mode -eq 'evaluate') { $javaArguments += @('--evaluate', '1000') }
    & $java @javaArguments
    if ($LASTEXITCODE -ne 0) { throw "Java process failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
