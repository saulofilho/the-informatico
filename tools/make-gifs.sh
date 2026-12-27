#!/bin/bash
# Cuts one short silent loop per film into img/. Needs ffmpeg and the project folders next to this one.
# usage: tools/make-gifs.sh
cd "$(dirname "$0")/.." || exit 1
P=..; O=img; mkdir -p $O
W="scale=640:360:flags=area"

gif() { # name colours filter ffmpeg-inputs...
  local name=$1 colours=$2 filter=$3; shift 3
  ffmpeg -v error -y "$@" -filter_complex \
    "${filter},split[x][y];[x]palettegen=max_colors=${colours}[p];[y][p]paletteuse=dither=none:diff_mode=rectangle" \
    -loop 0 "$O/$name.gif" || echo "failed: $name"
}

gif webgalaxy 32 "[0]fps=8,$W" -ss 0.5 -t 6.5 -i $P/web-galaxy/build/film/web-galaxy-film.mp4 &
gif medieval  32 "[0]fps=10,$W" -ss 1 -t 7 -i $P/medieval-monsters-sounds-fm1/build/film/mm-sounds-film.mp4 &
gif glitch    32 "[0]fps=10,$W" -ss 1 -t 7 -i $P/glitch/build/film/glitch-film.mp4 &
gif germinate 16 "[0]fps=10,$W" -ss 0 -t 7 -i $P/germinate-c64/build/film/germinate-film.mp4 &
gif hound     16 "[0]fps=12,$W" -ss 2 -t 8 -i $P/hound-exe/builds/promo/hound-exe-promo-en-16x9.mp4 &
gif h3ll0     32 "[0]fps=8,crop=1920:1080,$W" -t 4 -i $P/films/style-b-flower/build/flower-style-b.mp4 &
CC=$P/cold-case-fm1/build/film/emu-scenes.mp4
gif coldcase  32 "[0]fps=10,scale=320:320:flags=area[a];[1]fps=10,scale=320:320:flags=area[b];[a][b]hstack,pad=640:360:0:20:0x080808" \
  -ss 9 -t 4 -i $CC -ss 34.5 -t 4 -i $CC &
wait
ls -la $O
