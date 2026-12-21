#!/bin/bash
# Downloads for the DEV type panel (data/benchmarks/results/fable_overfit_critique.md Sec. 2). Each source into its own new
# directory under $DL (untrusted data: nothing here is executed; build.py reads them with python -I). Licence per source in
# build.py SOURCES. Total about 0.4 GB. Idempotent: an existing non-empty directory is skipped.
set -u
DL=${DL:-/data20/chandan.singh/data/downloads/type_panel}
mkdir -p "$DL"
get() {  # get NAME URL [URL ...]
  local d="$DL/$1"; shift
  if [ -d "$d" ] && [ -n "$(ls -A "$d")" ]; then echo "skip $d"; return; fi
  mkdir -p "$d"
  for u in "$@"; do curl -sSfL --retry 3 -m 900 -o "$d/$(basename "${u%%\?*}" | sed 's/%23/_/')" "$u" || echo "FAIL $u"; done
}
get usgs_quakes https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.csv
# GHCN-Daily 2026: only the first 24 MB of the gzip stream (about 100 MB of CSV)
if [ ! -d "$DL/ghcn_2026" ]; then mkdir -p "$DL/ghcn_2026"; curl -sSL -m 600 https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_year/2026.csv.gz | head -c 25165824 > "$DL/ghcn_2026/2026_head.csv.gz"; fi
get pageviews https://dumps.wikimedia.org/other/pageviews/2026/2026-12/pageviews-20261212-120000.gz
get gharchive $(for h in 12 13 14 15 16 17; do echo https://data.gharchive.org/2026-12-12-$h.json.gz; done)
get tatoeba https://downloads.tatoeba.org/exports/per_language/deu/deu_sentences.tsv.bz2 https://downloads.tatoeba.org/exports/per_language/jpn/jpn_sentences.tsv.bz2 https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences.tsv.bz2
for l in ja zh ar de ko; do get wikinews_$l https://dumps.wikimedia.org/${l}wikinews/latest/${l}wikinews-latest-pages-articles.xml.bz2; done
get oasst2 https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/main/2023-11-05_oasst2_ready.messages.jsonl.gz
get peps https://github.com/python/peps/archive/refs/heads/main.tar.gz
get rust_book https://github.com/rust-lang/book/archive/refs/heads/main.tar.gz
get cpython https://www.python.org/ftp/python/3.14.2/Python-3.14.2.tar.xz
CDN=https://cdnjs.cloudflare.com/ajax/libs
get cdnjs_min $CDN/react/18.3.1/umd/react.production.min.js $CDN/react-dom/18.3.1/umd/react-dom.production.min.js \
  $CDN/three.js/0.170.0/three.module.min.js $CDN/bootstrap/5.3.3/css/bootstrap.min.css $CDN/bootstrap/5.3.3/js/bootstrap.bundle.min.js \
  $CDN/jquery/3.7.1/jquery.min.js $CDN/lodash.js/4.17.21/lodash.min.js $CDN/d3/7.9.0/d3.min.js $CDN/vue/3.5.13/vue.global.prod.min.js \
  $CDN/echarts/5.5.1/echarts.min.js $CDN/plotly.js/2.35.2/plotly.min.js $CDN/Chart.js/4.4.1/chart.umd.min.js \
  $CDN/moment.js/2.30.1/moment-with-locales.min.js $CDN/tensorflow/4.22.0/tf.min.js $CDN/font-awesome/6.7.2/css/all.min.css \
  $CDN/mathjax/3.2.2/es5/tex-mml-chtml.min.js $CDN/leaflet/1.9.4/leaflet.min.js $CDN/ace/1.36.5/ace.min.js $CDN/mermaid/11.4.1/mermaid.min.js
# Ubuntu IRC logs, 2026-11-15 .. 2026-12-12, a fixed list of channels (small files; missing ones are skipped)
if [ ! -d "$DL/ubuntu_irc" ]; then
  mkdir -p "$DL/ubuntu_irc"
  for d in $(seq 0 27); do day=$(date -u -d "2026-11-15 + $d day" +%Y/%m/%d)
    for c in ubuntu ubuntu-devel ubuntu-server ubuntu-kernel ubuntu-release ubuntu-desktop ubuntu-meeting kubuntu-devel launchpad juju cloud-init ubuntu-de ubuntu-it ubuntu-security ubuntu-mirrors snappy; do
      curl -sSf -m 60 -o "$DL/ubuntu_irc/${day//\//-}_$c.txt" "https://irclogs.ubuntu.com/$day/%23$c.txt" 2>/dev/null || rm -f "$DL/ubuntu_irc/${day//\//-}_$c.txt"
    done; done
fi
du -sh "$DL"/*
