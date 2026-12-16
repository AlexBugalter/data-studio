$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:UV_CACHE_DIR="$PWD\.cache"
$env:UV_PYTHON_INSTALL_DIR="$PWD\.py"
$python="$PWD\.venv\Scripts\python.exe"
if (!(Test-Path $python)) {
    uv venv --python 3.12 .venv --system-certs
    if ($LASTEXITCODE) { throw 'Python 3.12 setup failed' }
}
if (!(Test-Path '.venv/Lib/site-packages/onnxruntime') -or !(Test-Path '.venv/Lib/site-packages/faiss')) {
    uv pip install --system-certs -r requirements.txt
    if ($LASTEXITCODE) { throw 'Dependency installation failed' }
}
& $python setup_model.py
if ($LASTEXITCODE) { throw 'Semantic model setup failed' }
if (!(Test-Path '.cache/pg/node_modules/@embedded-postgres/windows-x64/native/bin/pg_ctl.exe')) {
    npm.cmd install --prefix .cache/pg --cache .cache/npm --ignore-scripts @embedded-postgres/windows-x64@19.0.0-beta.20
    if ($LASTEXITCODE) { throw 'PostgreSQL installation failed' }
}
& "$PSScriptRoot\pg.ps1"
& $python manage.py migrate --noinput
if ($LASTEXITCODE) { throw 'Migration failed' }
& $python manage.py demo
if ($LASTEXITCODE) { throw 'Demo setup failed' }
Write-Host 'http://127.0.0.1:8765/  |  Accounts: private\accounts.json'
& $python serve.py
