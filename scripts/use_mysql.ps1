param([switch]$CopyPassword)

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$credentialPath = Join-Path $projectRoot '.mysql-credential.xml'
if (-not (Test-Path -LiteralPath $credentialPath)) {
    throw 'MySQL project credential is missing. Set up the project MySQL container first.'
}

$mysqlCredential = Import-Clixml -LiteralPath $credentialPath
$env:UIE_MYSQL_HOST = '127.0.0.1'
$env:UIE_MYSQL_PORT = '3307'
$env:UIE_MYSQL_USER = $mysqlCredential.UserName
$env:UIE_MYSQL_PASSWORD = $mysqlCredential.GetNetworkCredential().Password
$env:UIE_MYSQL_DATABASE = 'uie_results'

$running = docker ps --filter 'name=^/uie-mysql$' --format '{{.Names}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker Desktop is not available.' }
if ($running -ne 'uie-mysql') {
    docker start uie-mysql | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Could not start the project MySQL container.' }
}

if ($CopyPassword) {
    Set-Clipboard -Value $env:UIE_MYSQL_PASSWORD
    Write-Host 'MySQL password copied to clipboard for Workbench.'
}
Write-Host 'Project MySQL ready: 127.0.0.1:3307, database uie_results.'
