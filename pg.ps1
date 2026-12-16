$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$bin="$PSScriptRoot\.cache\pg\node_modules\@embedded-postgres\windows-x64\native\bin"
New-Item -ItemType Directory -Force private | Out-Null
if (!(Test-Path private/pg/PG_VERSION)) {
    if (!(Test-Path private/dbpass)) {
        .venv\Scripts\python -c "import secrets,pathlib;pathlib.Path('private/dbpass').write_text(secrets.token_hex(32))"
    }
    & "$bin\initdb.exe" -D private/pg -U studio --pwfile=private/dbpass -A scram-sha-256 -E UTF8 --locale=C
    if ($LASTEXITCODE) {throw 'initdb failed'}
}
& "$bin\pg_ctl.exe" -D private/pg status
if ($LASTEXITCODE) {
    & "$bin\pg_ctl.exe" -D private/pg -l private/pg.log -o "-p 55482 -h 127.0.0.1" -w start
    if ($LASTEXITCODE) {throw 'pg_ctl failed'}
}
