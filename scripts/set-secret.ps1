# 把一个密钥写进 .env：提示输入两次（不显示），不经过命令行参数、不落别的文件。
# 写的是 NEKOTOBA_DAV_PASSWORD 时，写完用 .env 里的地址、账户连一次 WebDAV，报 HTTP 状态和看到几项。
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\set-secret.ps1 NEKOTOBA_DAV_PASSWORD
#
# 从 Mac 经 SSH 运行要加 -t（要一个终端才能提示输入）。
param([Parameter(Mandatory = $true)][string]$Key)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$envPath = Join-Path (Split-Path $PSScriptRoot -Parent) '.env'
if (-not (Test-Path $envPath)) { throw "找不到 $envPath：先把 .env.example 复制成 .env" }

function Plain($s) { [Runtime.InteropServices.Marshal]::PtrToStringBSTR([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)) }
$a = Plain (Read-Host $Key -AsSecureString)
$b = Plain (Read-Host '再输一次' -AsSecureString)
if ($a -cne $b) { throw '两次不一样，没有写入' }
if (-not $a) { throw '是空的，没有写入' }

# docker compose 的 env_file：单引号里原样；值里本身有单引号时改用双引号，$ 写成 $$ 免得被当成变量
if ($a.Contains("'")) { $val = '"' + ($a.Replace('\', '\\').Replace('"', '\"').Replace('$', '$$')) + '"' } else { $val = "'" + $a + "'" }

$lines = @(Get-Content $envPath -Encoding UTF8)
$found = $false
$out = @(foreach ($l in $lines) { if ($l -match ('^' + [regex]::Escape($Key) + '=')) { $found = $true; "$Key=$val" } else { $l } })
if (-not $found) { $out += "$Key=$val" }
[IO.File]::WriteAllLines($envPath, $out, (New-Object Text.UTF8Encoding $false))
"已写进 $envPath"

if ($Key -eq 'NEKOTOBA_DAV_PASSWORD') {
    $cfg = @{}
    foreach ($l in $out) { if ($l -match '^([A-Z0-9_]+)=(.*)$') { $cfg[$matches[1]] = $matches[2].Trim("'").Trim('"') } }
    $url = $cfg['NEKOTOBA_DAV_URL'].TrimEnd('/') + '/'
    if ($cfg['NEKOTOBA_DAV_ROOT']) { $url += $cfg['NEKOTOBA_DAV_ROOT'].Trim('/') + '/' }
    Add-Type -AssemblyName System.Net.Http
    $h = New-Object System.Net.Http.HttpClient
    $basic = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("$($cfg['NEKOTOBA_DAV_USER']):$a"))
    $h.DefaultRequestHeaders.Authorization = New-Object System.Net.Http.Headers.AuthenticationHeaderValue('Basic', $basic)
    $req = New-Object System.Net.Http.HttpRequestMessage((New-Object System.Net.Http.HttpMethod 'PROPFIND'), $url)
    $req.Headers.Add('Depth', '1')
    try {
        $r = $h.SendAsync($req).Result
        $n = ([regex]::Matches($r.Content.ReadAsStringAsync().Result, '<([A-Za-z]+:)?response[\s>]')).Count
        "用 $($cfg['NEKOTOBA_DAV_USER']) 连 WebDAV：HTTP $([int]$r.StatusCode)，看到 $([math]::Max(0, $n - 1)) 项（207 且看到 raw、content 就对了）"
    } catch { "连 WebDAV 失败：$($_.Exception.InnerException.Message)" }
}
