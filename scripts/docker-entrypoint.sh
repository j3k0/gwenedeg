#!/bin/sh
set -eu

MODELS_DIR="${GWENEDEG_MODELS_DIR:-/models}"
BIN="/usr/local/bin/gwenedeg"

download_file() {
    url="$1"
    dst="$2"
    if [ -f "$dst" ] && [ -s "$dst" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    tmp="${dst}.part"
    echo "[gwenedeg] downloading $(basename "$dst") ..." >&2
    if [ -n "${HF_TOKEN:-}" ]; then
        curl -fL --retry 5 --retry-delay 3 -C - -H "Authorization: Bearer ${HF_TOKEN}" -o "$tmp" "$url"
    else
        curl -fL --retry 5 --retry-delay 3 -C - -o "$tmp" "$url"
    fi
    mv -f "$tmp" "$dst"
}

resolve_shortcut() {
    name="$1"
    is_serve="$2"
    RESOLVED_MODEL=""
    DEFAULT_ARGS=""
    case "$name" in
        qwen4-35b-a3b-q4t|qwen4-35b-q4t|qwen4-q4t)
            base="https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF/resolve/main"
            dir="$MODELS_DIR/qwen4-35b-a3b-q4t"
            f1="$dir/Qwen4-35B-A3B-Q4T-v1-00001-of-00002.gguf"
            f2="$dir/Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf"
            download_file "$base/Qwen4-35B-A3B-Q4T-v1-00001-of-00002.gguf" "$f1"
            download_file "$base/Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf" "$f2"
            RESOLVED_MODEL="$f1"
            if [ "$is_serve" = "1" ]; then
                DEFAULT_ARGS="--repack --ctx 131072 -k q8-dot --draft mtp -G 6 --tau 0.5 --host 0.0.0.0 --port 8080"
            else
                DEFAULT_ARGS="--repack -c 131072 -k q8-dot -D mtp -G 6 --tau 0.5"
            fi
            ;;
        qwen4-35b-a3b-q3t|qwen4-35b-q3t|qwen4-q3t)
            base="https://huggingface.co/fovea-cc/Qwen4-35B-A3B-Q4T-GGUF/resolve/main"
            dir="$MODELS_DIR/qwen4-35b-a3b-q3t"
            f1="$dir/Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf"
            f2="$dir/Qwen4-35B-A3B-Q3T-v1-00002-of-00002.gguf"
            q4t_f2="$MODELS_DIR/qwen4-35b-a3b-q4t/Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf"
            download_file "$base/Qwen4-35B-A3B-Q3T-v1-00001-of-00002.gguf" "$f1"
            if [ ! -s "$f2" ] && [ -s "$q4t_f2" ]; then
                mkdir -p "$dir"
                ln -sf "$q4t_f2" "$f2"
            else
                download_file "$base/Qwen4-35B-A3B-Q4T-v1-00002-of-00002.gguf" "$f2"
            fi
            RESOLVED_MODEL="$f1"
            if [ "$is_serve" = "1" ]; then
                DEFAULT_ARGS="--repack --ctx 131072 -k q8-dot --draft mtp -G 6 --tau 0.5 --host 0.0.0.0 --port 8080"
            else
                DEFAULT_ARGS="--repack -c 131072 -k q8-dot -D mtp -G 6 --tau 0.5"
            fi
            ;;
        qwen3-0.6b)
            dir="$MODELS_DIR/qwen3-0.6b"
            f1="$dir/Qwen3-0.6B-Q8_0.gguf"
            download_file "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf" "$f1"
            RESOLVED_MODEL="$f1"
            if [ "$is_serve" = "1" ]; then
                DEFAULT_ARGS="--ctx 32768 -k q8-dot --host 0.0.0.0 --port 8080"
            else
                DEFAULT_ARGS="-c 32768 -k q8-dot"
            fi
            ;;
        qwen3.5-0.8b)
            dir="$MODELS_DIR/qwen3.5-0.8b"
            f1="$dir/Qwen3.5-0.8B-Q8_0.gguf"
            download_file "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf" "$f1"
            RESOLVED_MODEL="$f1"
            if [ "$is_serve" = "1" ]; then
                DEFAULT_ARGS="--ctx 32768 -k q8-dot --host 0.0.0.0 --port 8080"
            else
                DEFAULT_ARGS="-c 32768 -k q8-dot"
            fi
            ;;
        qwen3.5-4b)
            dir="$MODELS_DIR/qwen3.5-4b"
            f1="$dir/Qwen3.5-4B-Q8_0.gguf"
            download_file "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf" "$f1"
            RESOLVED_MODEL="$f1"
            if [ "$is_serve" = "1" ]; then
                DEFAULT_ARGS="--ctx 32768 -k q8-dot --host 0.0.0.0 --port 8080"
            else
                DEFAULT_ARGS="-c 32768 -k q8-dot"
            fi
            ;;
        *)
            return 1
            ;;
    esac
    return 0
}

if [ "${1:-}" = "list-models" ]; then
    cat <<'EOF'
Built-in auto-download model shortcuts (cached in /models):
  qwen4-35b-a3b-q4t   fovea-cc/Qwen4-35B-A3B-Q4T-GGUF Q4T-v1 (20.2 GiB trunk + 20.3 GiB SSD Engram, MTP, 128K q8-dot)
  qwen4-35b-a3b-q3t   fovea-cc/Qwen4-35B-A3B-Q4T-GGUF Q3T-v1 (16.86 GiB trunk + shared 20.27 GiB SSD Engram, MTP, 128K q8-dot)
  qwen3-0.6b          unsloth/Qwen3-0.6B-GGUF Q8_0 (639 MB)
  qwen3.5-0.8b        unsloth/Qwen3.5-0.8B-GGUF Q8_0 (812 MB)
  qwen3.5-4b          unsloth/Qwen3.5-4B-GGUF Q8_0 (4.5 GB)

Examples:
  docker run --rm -p 8080:8080 -v gwenedeg-models:/models jeko/gwenedeg serve qwen4-35b-a3b-q4t
  docker run --rm -it -v gwenedeg-models:/models jeko/gwenedeg qwen3-0.6b -i "Hello!"
EOF
    exit 0
fi

# Case 1: `serve <shortcut> [extra flags...]`
if [ "${1:-}" = "serve" ] && [ -n "${2:-}" ] && [ ! -e "$2" ]; then
    if resolve_shortcut "$2" 1; then
        shift 2
        # shellcheck disable=SC2086
        exec "$BIN" serve "$RESOLVED_MODEL" $DEFAULT_ARGS "$@"
    fi
fi

# Case 2: `<shortcut> [extra flags...]`
if [ -n "${1:-}" ] && [ ! -e "$1" ]; then
    if resolve_shortcut "$1" 0; then
        shift 1
        # shellcheck disable=SC2086
        exec "$BIN" "$RESOLVED_MODEL" $DEFAULT_ARGS "$@"
    fi
fi

exec "$BIN" "$@"
