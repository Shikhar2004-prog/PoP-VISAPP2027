#!/bin/bash
# Mirror /storage/shikhar/visapp_pop to the private GitHub repo Shikhar2004-prog/PoP-VISAPP2027.
# usage: code/sync_github.sh "commit message"
set -e
cd /storage/shikhar/visapp_pop
MSG=${1:-"Sync research folder"}
LIM=$((99*1000*1000))   # GitHub rejects files >= 100 MB
BIG=$(find . -path ./.git -prune -o -type f -size +${LIM}c -print)
if [ -n "$BIG" ]; then echo "Files over 99 MB (not committed):"; echo "$BIG"; for f in $BIG; do echo "/${f#./}" >> .gitignore; done; fi
git add -A
git diff --cached --quiet || git commit -q -m "$MSG"
git push -u origin master 2>&1 | tail -2
