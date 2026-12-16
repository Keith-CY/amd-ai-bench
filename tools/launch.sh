#!/bin/bash
# Launch from a Mac with an existing, trusted SSH connection and a staged Ubuntu cache.
set -euo pipefail
umask 077
die() { printf '%s\n' "$*" >&2; exit 1; }
[[ "$(/usr/bin/uname -s)" == Darwin ]] || die "Run this script on macOS."
if [[ -f "$(dirname "$0")/build_launcher.py" && "$(basename "$0")" == launch.sh ]]; then
    die 'Build the standalone script with python3 tools/build_launcher.py first.'
fi
target="${1:-}"
if [[ -z "$target" ]]; then read -r -p "Ubuntu SSH login (user@host)  " target; fi
[[ "$target" =~ ^[a-zA-Z_][a-zA-Z0-9_.-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || die "Expected user@host."
mode="${2:-run}"
case "$mode" in run|new|resume|retry|stop) ;; *) die "Choose run, resume, stop, retry or new.";; esac
tmp=$(mktemp -d /tmp/radeon-ssh.XXXXXXXX)
control="$tmp/sock"
finish() {
    /usr/bin/ssh -S "$control" -O exit "$target" >/dev/null 2>&1 || true
    rmdir "$tmp" 2>/dev/null || true
}
trap finish EXIT
remote() {
    /usr/bin/ssh -T -S "$control" -o ControlMaster=auto -o ControlPersist=100 \
        -o ConnectTimeout=12 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
        -o ClearAllForwardings=yes -o ForwardAgent=no -o ForwardX11=no \
        -o StrictHostKeyChecking=yes "$target" "$@"
}
out="$HOME/Downloads/GEEKOM-8050S"
mkdir -p "$out"
logfile=$(mktemp "$out/monitor-scenarios-XXXXXXXX")
echo "Qwen4-35B-A3B  /  Q4 and Q8  /  MTP off and on  /  192 requests"
echo "Mac monitor log  $logfile"
if [[ "$mode" != resume ]]; then
remote "bash -s -- $mode" <<'END_RADEON_START' | tee -a "$logfile"
set -euo pipefail
umask 077
cd "$HOME/geekom-8050s-v31" || { echo 'Stage the Ubuntu cache with linux/assets.py fetch first.'; exit 1; }
pointer=current-scenarios-v1-task
prev=
if [[ -f "$pointer" ]]; then
    prev=$(cat "$pointer")
    [[ "$prev" =~ ^task-[A-Za-z0-9]{8}$ && -f "$prev" && ! -L "$prev" ]] || exit 1
fi
if [[ "$1" == stop ]]; then
    [[ -n "$prev" && ! -f "$prev.exit" ]] || { echo "No active workload."; exit 0; }
    touch "$prev.stop"
    echo "Stop requested for $prev. The active request can finish. Use retry to continue."
    exit 0
fi
exec 8>>.scenarios-v1.lock
if ! flock -n 8; then echo 'Attaching to the active job.'; exit 0; fi
if [[ -n "$prev" && "$1" != new ]]; then
    if [[ "$1" != retry || ( -s "$prev.exit" && $(cat "$prev.exit") == 0 ) ]]; then
        echo "Reading the previous job $prev. Use new for a fresh run."
        exit 0
    fi
fi
[[ -d Qwen4-GGUF && -r /dev/kfd && -w /dev/kfd ]] || { echo 'Missing model cache or GPU access.'; exit 1; }
if [[ -n "$prev" && "$1" == retry ]]; then
    job=$prev
    code_dir="$job.code"
    [[ -d "$code_dir" && ! -L "$code_dir" && -f "$code_dir/scenarios.py" ]] || exit 1
    rm -f -- "$job.stop" "$job.exit"
else
    job=$(mktemp task-XXXXXXXX)
    code_dir="$job.code"
    mkdir "$code_dir"
# EMBED_SOURCES
    python3 -I -m py_compile "$code_dir"/*.py
fi
printf '%s\n' "$job" > "$job.pointer"
mv "$job.pointer" "$pointer"
nohup bash -c '
    set -eu
    rc=0
    python3 -I -u "$1/scenarios.py" --job "$2" || rc=$?
    printf "%d\n" "$rc" > "$2.exit.tmp"
    mv "$2.exit.tmp" "$2.exit"
    exit "$rc"
' queue "$code_dir" "$job" </dev/null >"$job" 2>&1 &
echo "Queued $job. Closing this terminal leaves it running. Repeat the command to reconnect."
END_RADEON_START
fi
if [[ "$mode" == stop ]]; then exit 0; fi
remote 'bash -s' <<'END_RADEON_MONITOR' | tee -a "$logfile" || die "Connection interrupted or job ended unexpectedly. Review $logfile and reconnect or use retry."
set -euo pipefail
cd "$HOME/geekom-8050s-v31"
job=$(cat current-scenarios-v1-task)
[[ "$job" =~ ^task-[A-Za-z0-9]{8}$ && -f "$job" && ! -L "$job" ]] || exit 1
last=0
while true; do
    count=$(wc -l < "$job")
    if (( count > last )); then sed -n "$((last+1)),${count}p" "$job"; last=$count; fi
    if [[ -f "$job.exit" ]]; then
        sed -n "$((last+1)),\$p" "$job"
        echo "Remote exit code $(cat "$job.exit")"
        break
    fi
    if flock -n .scenarios-v1.lock true && [[ ! -f "$job.exit" ]]; then
        echo 'Job not running. Use retry to recover saved requests.'
        exit 1
    fi
    sleep 4
done
END_RADEON_MONITOR
name=$(awk '/^ARCHIVE /{n=$2}END{print n}' "$logfile")
digest=$(awk '/^ARCHIVE /{n=$3}END{print n}' "$logfile")
[[ "$name" =~ ^task-[a-zA-Z0-9]{8}\.zip$ && "$digest" =~ ^[a-f0-9]{64}$ ]] || die "No valid result archive. Check $logfile and use retry."
dest=$(mktemp -d "$out/run-scenarios-XXXXXXXX")
remote "cd ~/geekom-8050s-v31 && cat '$name'" > "$dest/$name"
actual=$(/usr/bin/shasum -a 256 "$dest/$name" | awk '{print $1}')
[[ "$actual" == "$digest" ]] || die "SHA-256 mismatch. Run again to retrieve a fresh copy."
/usr/bin/unzip -tq "$dest/$name" >/dev/null || die "Incomplete archive."
for file in report.html summary.txt summary.csv by_prompt.csv paired.csv requests.csv; do
    /usr/bin/unzip -p "$dest/$name" "$file" > "$dest/$file"
done
echo "Report  $dest/report.html"
echo "Archive  $dest/$name"
if ! grep -q '^complete ' "$dest/summary.txt"; then
    echo "Partial run. Use retry after checking the report."
    exit 2
fi
