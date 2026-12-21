param([switch]$SkipImport)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$credentialPath = Join-Path $projectRoot '.mysql-credential.xml'
$containerName = 'uie-mysql'

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker Desktop is required. Install/start Docker Desktop, then run this script again.'
}
$containers = docker ps -a --format '{{.Names}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop is not running.' }

if ($containers -contains $containerName) {
    if (-not (Test-Path -LiteralPath $credentialPath)) {
        throw 'The project MySQL container exists but its local credential is missing.'
    }
} else {
    if (Test-Path -LiteralPath $credentialPath) {
        throw 'A local MySQL credential exists without its matching container.'
    }
    $password = [guid]::NewGuid().ToString('N')
    $credential = [pscredential]::new(
        'root', (ConvertTo-SecureString $password -AsPlainText -Force)
    )
    $credential | Export-Clixml -LiteralPath $credentialPath
    docker run -d --name $containerName --restart unless-stopped `
        -p 127.0.0.1:3307:3306 `
        -v uie_mysql_project_data:/var/lib/mysql `
        -e "MYSQL_ROOT_PASSWORD=$password" mysql:8.0 | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Remove-Item -LiteralPath $credentialPath -Force
        throw 'Could not create the project MySQL container.'
    }
}

. (Join-Path $PSScriptRoot 'use_mysql.ps1')
$ready = $false
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    python -c "import mysql.connector,os; c=mysql.connector.connect(host=os.environ['UIE_MYSQL_HOST'],port=int(os.environ['UIE_MYSQL_PORT']),user=os.environ['UIE_MYSQL_USER'],password=os.environ['UIE_MYSQL_PASSWORD']); c.close()" 2>$null
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
    Start-Sleep -Seconds 1
}
if (-not $ready) { throw 'MySQL did not become ready. Check Docker Desktop.' }

Push-Location $projectRoot
try {
    python scripts/mysql_results.py init
    if ($LASTEXITCODE -ne 0) { throw 'MySQL table setup failed.' }
    if (-not $SkipImport) {
        python scripts/mysql_results.py import `
            data/mysql_seed/tune_metrics.csv `
            data/mysql_seed/test_metrics.csv `
            data/mysql_seed/challenging_metrics.csv
        if ($LASTEXITCODE -ne 0) { throw 'Result import failed.' }
    }
    python scripts/mysql_results.py counts
    if ($LASTEXITCODE -ne 0) { throw 'Partition count check failed.' }
} finally {
    Pop-Location
}
