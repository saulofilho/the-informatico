#!/bin/bash
# Makes the TV's copies of the films (films/*.mp4): 640 wide, up to 30 fps, H.264 + AAC.
# Needs ffmpeg and the project folders next to this one. usage: tools/make-films.sh
cd "$(dirname "$0")/.." || exit 1
P=..; mkdir -p films
film() { # name input fps
  ffmpeg -v error -y -i "$2" -vf "fps=$3,scale=640:-2:flags=lanczos,format=yuv420p" -c:v libx264 -preset slow -crf 21 -threads 3 \
    -c:a aac -b:a 128k -ac 2 -movflags +faststart "films/$1.mp4" || echo "failed: $1"
}
film webgalaxy $P/web-galaxy/build/film/web-galaxy-film.mp4 30 &
film h3ll0     $P/films/style-b-flower/build/flower-style-b.mp4 24 &
film medieval  $P/medieval-monsters-sounds-fm1/build/film/mm-sounds-film.mp4 25 &
film glitch    $P/glitch/build/film/glitch-film.mp4 25 &
film hound     $P/hound-exe/builds/promo/hound-exe-promo-en-16x9.mp4 30 &
film germinate $P/germinate-c64/build/film/germinate-film.mp4 25 &
film coldcase  $P/cold-case-fm1/build/film/cold-case-film.webm 30 &
wait
ls -la films
