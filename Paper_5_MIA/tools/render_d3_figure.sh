#!/bin/sh
# Render a D3 figure page to vector PDF + PNG preview with headless Chrome.
#   tools/render_d3_figure.sh figs/d3/fig1_design.html figs/publication/fig1_design
# The page sets its own @page size; the PNG window matches it at 96 dpi.
set -e
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
SRC="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
OUT="$2"
W="${3:-692}"; H="${4:-669}"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files \
  --virtual-time-budget=3000 --print-to-pdf="$OUT.pdf" "file://$SRC" 2>/dev/null
"$CHROME" --headless=new --disable-gpu --allow-file-access-from-files --hide-scrollbars \
  --force-device-scale-factor=3 --window-size="$W,$H" --virtual-time-budget=3000 \
  --screenshot="$OUT.png" "file://$SRC" 2>/dev/null
echo "wrote $OUT.pdf $OUT.png"
