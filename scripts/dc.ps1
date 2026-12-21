# 经 SSH 操作 docker compose 用：  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\dc.ps1 up -d
#
# 为什么要它：Windows 上 docker 只要在 PATH 里找得到 docker-credential-wincred，就去 Windows 凭据管理器取登录信息；
# SSH 会话没有交互登录，取不到，连拉公开镜像都会报 "A specified logon session does not exist"。
# 这里把 Docker 的 bin 目录从 PATH 拿掉、用一份不带凭据助手的配置（只拉公开镜像，不需要登录），直接连 Docker Desktop 的 Linux 引擎。
# 在 Windows 桌面上自己的终端里，直接用 docker compose 就行，不需要它。
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$bin = 'D:\Program Files\Docker\Docker\resources'
if ($env:NEKOTOBA_DOCKER_RESOURCES) { $bin = $env:NEKOTOBA_DOCKER_RESOURCES }
$env:Path = (($env:Path -split ';') | Where-Object { $_ -and $_ -notmatch 'Docker\\resources\\bin' }) -join ';'
$cfg = Join-Path $env:LOCALAPPDATA 'nekotoba\docker-config'
New-Item -ItemType Directory -Force $cfg | Out-Null
$plugins = (Join-Path $bin 'cli-plugins').Replace('\', '\\')
"{`"cliPluginsExtraDirs`": [`"$plugins`"]}" | Set-Content -Encoding ascii (Join-Path $cfg 'config.json')
$env:DOCKER_CONFIG = $cfg
$env:DOCKER_HOST = 'npipe:////./pipe/dockerDesktopLinuxEngine'
Set-Location (Split-Path $PSScriptRoot -Parent)
& (Join-Path $bin 'bin\docker.exe') compose @args
exit $LASTEXITCODE
