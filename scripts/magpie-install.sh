#!/bin/bash
# 安装或更新 Mac 这一侧：voicememo 命令装到 ~/.local/bin；nekotoba skill 和 voicememo 的 MCP 交给 Magpie，给 Claude Code 和 Codex 用。
# 旧的 voicememo skill（2026-12-21 以前的名字）如果还在，换成 nekotoba。
# MCP 只留在这台 Mac（--local）：它要读这台 Mac 的语音备忘录和钥匙串。重复运行就是更新。
set -euo pipefail
cd "$(dirname "$0")/.."
MAGPIE="$(command -v magpie || echo /Applications/magpie.app/Contents/MacOS/magpie)"
SYNC="$HOME/.claude/skills/harness-sync/scripts/harness_sync.py"
if [ ! -x "$MAGPIE" ]; then
  # 没装 Magpie 的机器：命令照装，skill 直接放进 harness-sync 的库，再由它链接和同步
  echo "== 命令"; uv tool install --python 3.12 --editable --reinstall .
  echo "== skill（没有 Magpie，走 harness-sync）"
  LIB="$HOME/.config/magpie/library/skills"
  mkdir -p "$LIB/nekotoba" && rsync -a --delete --exclude .DS_Store skill/ "$LIB/nekotoba/"
  python3 "$SYNC" link
  echo "装好了。推到别的电脑：python3 $SYNC status，看过再 sync（删 skill 要加 --prune）。"
  exit 0
fi
LIBRARY="$HOME/.config/magpie/library/skills/nekotoba"
OLD="$HOME/.config/magpie/library/skills/voicememo"

echo "== 命令"
uv tool install --python 3.12 --editable --reinstall .

echo "== skill"
if [ -d "$OLD" ]; then
  rm -rf "$OLD"
  rm -f "$HOME/.claude/skills/voicememo" "$HOME/.codex/skills/voicememo" "$HOME/.agents/skills/voicememo"
  echo "已去掉旧的 voicememo skill（别的电脑上的要用 harness-sync 的 sync --prune 才会去掉）"
fi
if [ -d "$LIBRARY" ]; then
  rsync -a --delete --exclude .magpie-library --exclude .DS_Store skill/ "$LIBRARY/"
  echo "已更新 Magpie 库里的 nekotoba skill"
else
  mkdir -p "$HOME/.agents/skills"
  rsync -a --delete --exclude .DS_Store skill/ "$HOME/.agents/skills/nekotoba/"
  "$MAGPIE" library skill hand-over nekotoba
  "$MAGPIE" library skill agents nekotoba claude,codex
fi

echo "== MCP"
if "$MAGPIE" library | awk '/^MCP servers/{m=1; next} /^[A-Z]/{m=0} m' | grep -qE '^[[:space:]]+voicememo[[:space:]]'; then
  echo "Magpie 里已经有 voicememo 的 MCP"
else
  "$MAGPIE" library mcp add voicememo "$HOME/.local/bin/voicememo" mcp agents=claude,codex --local
fi

"$MAGPIE" library sync
echo "装好了。已经开着的 Claude Code、Codex 会话要重开才能用上新的 MCP 工具。"
