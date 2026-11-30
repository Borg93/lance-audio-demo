#!/usr/bin/env bash
# Local stand-ins for the remote media the e2e checks cannot reach from the sandbox: test-pattern clips and stills.
set -euo pipefail
cd "$(dirname "$0")/fixtures"
ff() { ffmpeg -nostdin -loglevel error -y "$@"; }
ff -f lavfi -i "testsrc2=size=640x360:rate=25:duration=12" -f lavfi -i "sine=frequency=440:duration=12" -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest clip-a.mp4
ff -f lavfi -i "mandelbrot=size=640x360:rate=25" -t 12 -c:v libx264 -pix_fmt yuv420p clip-b.mp4
ff -f lavfi -i "life=size=320x180:mold=10:rate=25:ratio=0.1:death_color=#202010:life_color=#ffb347,scale=640:360:flags=neighbor" -t 12 -c:v libx264 -pix_fmt yuv420p clip-c.mp4
ff -f lavfi -i "gradients=size=640x480:seed=3" -frames:v 1 still-a.jpg
ff -f lavfi -i "gradients=size=640x480:seed=9:c0=0x1f5f8b:c1=0xd9822b" -frames:v 1 still-b.jpg
