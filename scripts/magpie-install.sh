#!/bin/bash
# 安装或更新 voicememo：命令装到 ~/.local/bin；skill 和 MCP 交给 Magpie，给 Claude Code 和 Codex 用。
# MCP 只留在这台 Mac（--local）：它要读这台 Mac 的语音备忘录和钥匙串。重复运行就是更新。
set -euo pipefail
cd "$(dirname "$0")/.."
MAGPIE="$(command -v magpie || echo /Applications/magpie.app/Contents/MacOS/magpie)"
LIBRARY="$HOME/.config/magpie/library/skills/voicememo"

echo "== 命令"
uv tool install --python 3.12 --editable --reinstall .

echo "== skill"
if [ -d "$LIBRARY" ]; then
  rsync -a --delete --exclude .magpie-library --exclude .DS_Store skill/ "$LIBRARY/"
  echo "已更新 Magpie 库里的 voicememo skill"
else
  mkdir -p "$HOME/.agents/skills"
  rsync -a --delete --exclude .DS_Store skill/ "$HOME/.agents/skills/voicememo/"
  "$MAGPIE" library skill hand-over voicememo
  "$MAGPIE" library skill agents voicememo claude,codex
fi

echo "== MCP"
if "$MAGPIE" library | awk '/^MCP servers/{m=1; next} /^[A-Z]/{m=0} m' | grep -qE '^[[:space:]]+voicememo[[:space:]]'; then
  echo "Magpie 里已经有 voicememo 的 MCP"
else
  "$MAGPIE" library mcp add voicememo "$HOME/.local/bin/voicememo" mcp agents=claude,codex --local
fi

"$MAGPIE" library sync
echo "装好了。已经开着的 Claude Code、Codex 会话要重开才能用上新的 MCP 工具。"
