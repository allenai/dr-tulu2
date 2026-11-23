# Shared by both Bash launchers.
usage() {
    cat <<EOF
Usage: ${0##*/} <corpus-file> <bm25-index-dir>

  1. <corpus-file>      Readable JSONL corpus or SQLite byte-offset index (.sqlite or .sqlite3).
  2. <bm25-index-dir>   Directory containing the Lucene BM25 index built for that corpus.

BrowseComp-Plus example from dr-horizons-client/:
  ./${0##*/} ../corpus/browsecomp-plus/corpus.jsonl ../corpus/browsecomp-plus/bm25
EOF
    if [[ ${0##*/} == launch_services_apptainer.sh ]]; then
        echo "Apptainer requires dr-horizons.sif beside this script, or DR_HORIZONS_SIF=/path/to/image.sif."
    else
        echo "Docker builds the service image on launch. Both data paths must be visible to the Docker daemon."
    fi
    echo "Optional environment: SERVICE_PORT (1214), TERMINAL_MAX_INPUT_CHARS (33554432)."
}
if [[ $# == 1 && $1 == --help ]]; then usage; exit 0; fi
if [[ $# != 2 ]]; then
    echo "Expected 2 positional arguments (corpus file, then BM25 index directory); received $#." >&2
    usage >&2
    exit 2
fi
if [[ ! -f $1 || ! -r $1 ]]; then
    echo "Argument 1 must be a readable corpus file: $1" >&2
    exit 2
fi
if [[ ! -d $2 || ! -r $2 || ! -x $2 ]]; then
    echo "Argument 2 must be an accessible BM25 index directory: $2" >&2
    exit 2
fi

corpus=$(realpath -- "$1")
index=$(realpath -- "$2")
port=${SERVICE_PORT:-1214}
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Invalid SERVICE_PORT: $port" >&2
    exit 2
fi

print_endpoints() {
    echo "search_server_url=http://127.0.0.1:$port/search"
    echo "terminal_server_url=http://127.0.0.1:$port/terminal"
}

# Offset indexes store shard paths relative to the SQLite file.
case "$corpus" in
    *.sqlite|*.sqlite3) corpus_mount="$(dirname -- "$corpus"):/corpus:ro" ;;
    *) corpus_mount="$corpus:/corpus/$(basename -- "$corpus"):ro" ;;
esac
