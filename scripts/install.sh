#!/bin/sh
# Installs a µSwarm node on Linux or macOS, with a service that keeps it running.
#
# What you trust when you run this straight from the network:
#   - whoever serves this script, and the TLS connection it came over: nothing checks the
#     script itself before your shell runs it, so download it, read it, then run it;
#   - the repository host: a tag or branch is whatever the host says it is. Only a full
#     commit id (--ref <40 hex digits>) pins the content, because git checks every object
#     against that id;
#   - the npm registry, for the dependencies named in package-lock.json. npm checks each
#     package against the hash in the lock file, and their install scripts are not run.
#
# The script never calls sudo. Run as root it installs for the whole machine; run as
# anyone else it installs for that user alone and touches nothing outside their home.
set -eu

# The release installed when neither --version nor --ref is given.
DEFAULT_VERSION="v0.1.0"
DEFAULT_REPO="https://github.com/bradAGI/uswarm.git"
# The oldest Node.js that runs the node: from 22.18 it strips the types from its .ts files.
MIN_NODE_MAJOR=22
MIN_NODE_MINOR=18
# What a node needs at run time, in the tree in $1; tests, docs and the desktop shell stay behind.
# Since the code moved under src/, that is three folders of it; earlier releases kept them at the top.
app_files() {
  if [ -d "$1/src/server" ]; then
    say "package.json package-lock.json src/server src/shared src/page workers LICENSE TERMS.md PRIVACY.md THIRD_PARTY_NOTICES.txt"
  else
    say "package.json package-lock.json public lib server workers"
  fi
}
NAME="uswarm"
SERVICE_USER="uswarm"
SYSTEMD_UNIT="uswarm.service"
LAUNCHD_LABEL="app.uswarm.node"
# Migration only: until µSwarm took its name this script installed under the name below, and
# the node kept its data in a directory of that name. An install of that kind, and its data, are
# moved to the names above when this script runs (find_previous, migrate_previous, move_data).
OLD_NAME="sidecar"
OLD_SYSTEMD_UNIT="sidecar.service"
OLD_LAUNCHD_LABEL="app.sidecar.node"

usage() {
  cat <<EOF
Usage: install.sh [options]

  --version <tag>   Release to install (default: $DEFAULT_VERSION)
  --ref <ref>       Any tag, branch or commit id instead; a full commit id is verified by git
  --repo <url>      Repository to fetch from (default: $DEFAULT_REPO)
  --source <path>   Install from a local directory or tarball instead of fetching
  --prefix <dir>    Where to install (default: /opt/uswarm as root, ~/.local/share/uswarm otherwise)
  --no-start        Write the service but do not enable or start it
  --uninstall       Remove what this script installed; the data directory is kept
  --purge           With --uninstall, remove the data directory too
  --help            Show this text

Run as root for a system-wide install with its own user and a systemd unit.
Run as yourself for an install in your home with a user unit (Linux) or a launchd agent (macOS).
An install made under the earlier name is moved to uswarm, its data directory with it.
EOF
}

say() { printf '%s\n' "$*"; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

is_commit_id() {
  case "$1" in *[!0-9a-f]*) return 1 ;; esac
  [ "${#1}" -eq 40 ]
}

# Sets every path the install uses. Uninstall calls it too, so both agree on where things are.
# The data directory is named as the node's own default (--data-dir) is, ~/.uswarm, or
# /var/lib/uswarm for the machine; old_data_dir is where the earlier name kept it.
layout() {
  os=$(uname -s)
  case "$os" in
    Linux|Darwin) ;;
    *) die "$os is not supported; see docs/12-server.md for Windows" ;;
  esac
  if [ "$(id -u)" -eq 0 ]; then
    # A machine-wide service on macOS needs a daemon and a hidden account; the per-user agent covers a Mac.
    [ "$os" = Linux ] || die "on macOS, run this as yourself, not as root"
    scope=system
    prefix=${opt_prefix:-/opt/$NAME}
    bin_dir=/usr/local/bin
    config_dir=/etc/$NAME
    data_dir=/var/lib/$NAME
    old_data_dir=/var/lib/$OLD_NAME
    service_kind=systemd-system
    service_file=/etc/systemd/system/$SYSTEMD_UNIT
    old_prefix=/opt/$OLD_NAME
    old_config_file=/etc/$OLD_NAME/$OLD_NAME.env
    old_service_file=/etc/systemd/system/$OLD_SYSTEMD_UNIT
  else
    scope=user
    prefix=${opt_prefix:-${XDG_DATA_HOME:-$HOME/.local/share}/$NAME}
    bin_dir=$HOME/.local/bin
    config_dir=${XDG_CONFIG_HOME:-$HOME/.config}/$NAME
    data_dir=$HOME/.$NAME
    old_data_dir=$HOME/.$OLD_NAME
    old_prefix=${XDG_DATA_HOME:-$HOME/.local/share}/$OLD_NAME
    old_config_file=${XDG_CONFIG_HOME:-$HOME/.config}/$OLD_NAME/$OLD_NAME.env
    if [ "$os" = Darwin ]; then
      service_kind=launchd
      service_file=$HOME/Library/LaunchAgents/$LAUNCHD_LABEL.plist
      log_file=$HOME/Library/Logs/$NAME.log
      old_service_file=$HOME/Library/LaunchAgents/$OLD_LAUNCHD_LABEL.plist
    else
      service_kind=systemd-user
      service_file=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$SYSTEMD_UNIT
      old_service_file=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$OLD_SYSTEMD_UNIT
    fi
  fi
  launcher=$bin_dir/$NAME
  # The command under the earlier name: the launcher of such an install, or the one an install
  # moved by the previous version of this script left to run uswarm. Either is removed.
  compat_launcher=$bin_dir/$OLD_NAME
  config_file=$config_dir/$NAME.env
  manifest=$prefix/manifest
  # These paths are written into generated shell, systemd and XML plist files.
  nl='
'
  case "$prefix$bin_dir$config_dir$data_dir" in
    *[\"\'\$\`\\\<\&\>%\ \	"$nl"]*) die "paths containing whitespace, quotes, %, dollar signs, backslashes, XML metacharacters or newlines are not supported" ;;
  esac
}

# True when this session can manage services of the kind this install uses.
service_manager_running() {
  case "$service_kind" in
    systemd-system) [ -d /run/systemd/system ] ;;
    systemd-user) systemctl --user show-environment >/dev/null 2>&1 ;;
    launchd) true ;;
  esac
}

launchd_domain() { printf 'gui/%s' "$(id -u)"; }
# True when the agent labeled $1 is loaded.
launchd_loaded() { launchctl print "$(launchd_domain)/$1" >/dev/null 2>&1; }

find_node() {
  node_path=$(command -v node) || die "Node.js $MIN_NODE_MAJOR.$MIN_NODE_MINOR or newer is needed and none was found.
$(node_hint)"
  case "$node_path" in
    *[\"\'\$\`\\\<\&\>%\ \	"$nl"]*) die "unsupported characters in node path: $node_path" ;;
  esac
  node_major=$("$node_path" -p 'process.versions.node.split(".")[0]')
  node_minor=$("$node_path" -p 'process.versions.node.split(".")[1]')
  { [ "$node_major" -gt "$MIN_NODE_MAJOR" ] || { [ "$node_major" -eq "$MIN_NODE_MAJOR" ] && [ "$node_minor" -ge "$MIN_NODE_MINOR" ]; }; } || die "Node.js $MIN_NODE_MAJOR.$MIN_NODE_MINOR or newer is needed; $node_path is $("$node_path" --version).
$(node_hint)"
  command -v npm >/dev/null || die "npm was not found next to $node_path; install it with Node.js"
  if [ "$os" = Darwin ] && [ "$(uname -m)" != arm64 ]; then
    die "Intel Macs are not supported: the transport ships no build for them"
  fi
  if [ "$scope" = system ]; then
    # The unit hides home directories from the service, so a Node.js installed in one could not start.
    case "$node_path" in
      /home/*|/root/*) die "$node_path is inside a home directory, which the system service cannot see.
Install Node.js system-wide, or run this script as yourself for a per-user install." ;;
    esac
  fi
}

# This script installs no toolchain: distribution packages are often older than the Node.js
# needed here, and the usual remedy is one more script piped to a root shell.
node_hint() {
  if [ "$os" = Darwin ]; then
    say "Install it from https://nodejs.org/en/download, or with Homebrew: brew install node"
  else
    say "Install it from https://nodejs.org/en/download, or from your distribution if its package
is new enough (check with: node --version). Then run this script again."
  fi
}

# Fetches $fetch_ref of $repo into $1 and checks that what arrived is what was asked for.
fetch_release() {
  command -v git >/dev/null || die "git is needed to fetch $fetch_ref; install it, or use --source"
  case "$repo" in -*) die "invalid --repo: $repo" ;; esac
  case "$fetch_ref" in -*) die "invalid --ref: $fetch_ref" ;; esac
  git init -q -- "$1"
  git -C "$1" remote add -- origin "$repo"
  git -C "$1" fetch -q --depth 1 origin -- "$fetch_ref"
  commit=$(git -C "$1" rev-parse FETCH_HEAD)
  if is_commit_id "$fetch_ref"; then
    expected=$fetch_ref
  else
    # Asked a second time, the host must name the same commit. This catches a tag and a
    # branch that share a name, or a mirror that is behind; it cannot catch a host that lies.
    expected=$(git -C "$1" ls-remote origin -- "$fetch_ref" "$fetch_ref^{}" | awk 'END { print $1 }')
  fi
  [ "$commit" = "$expected" ] || die "asked for $fetch_ref (${expected:-not found}) but fetched $commit"
  git -C "$1" -c advice.detachedHead=false checkout -q --detach "$commit"
  say "Fetched $fetch_ref at commit $commit"
}

# Prints the directory holding the tree to install from a local directory or tarball.
local_source() {
  if [ -d "$opt_source" ]; then
    say "$opt_source"
    return
  fi
  [ -f "$opt_source" ] || die "$opt_source is neither a directory nor a file"
  mkdir "$work/source"
  tar -xf "$opt_source" -C "$work/source"
  if [ -n "$(find "$work/source" -type l 2>/dev/null)" ]; then
    die "$opt_source contains symbolic links, which are not allowed"
  fi
  # A release tarball holds the tree inside one directory.
  set -- "$work/source"/*
  if [ ! -f "$work/source/package.json" ] && [ "$#" -eq 1 ] && [ -d "$1" ]; then
    say "$1"
  else
    say "$work/source"
  fi
}

install_app() {
  [ -f "$1/package.json" ] && [ -f "$1/$(app_entry "$1")" ] && [ -f "$1/scripts/install.sh" ] \
    || die "$1 does not hold a µSwarm tree"
  rm -rf "$prefix/app.new"
  mkdir -p "$prefix/app.new"
  for item in $(app_files "$1"); do
    mkdir -p "$prefix/app.new/$(dirname "$item")"
    cp -R "$1/$item" "$prefix/app.new/$item"
  done
  say "Installing dependencies"
  (cd "$prefix/app.new" && npm ci --omit=dev --ignore-scripts --no-audit --no-fund)
  # The old tree stays in place until the new one is complete.
  rm -rf "$prefix/app.old"
  if [ -d "$prefix/app" ]; then mv "$prefix/app" "$prefix/app.old"; fi
  mv "$prefix/app.new" "$prefix/app"
  rm -rf "$prefix/app.old"
  # Kept so the install can be removed later without fetching anything.
  cp "$1/scripts/install.sh" "$prefix/install.sh"
}

create_service_user() {
  if id "$service_user" >/dev/null 2>&1; then return; fi
  if command -v useradd >/dev/null; then
    useradd --system --user-group --home-dir "$data_dir" --no-create-home --shell /usr/sbin/nologin "$service_user"
  else
    # BusyBox, as on Alpine.
    addgroup -S "$service_user"
    adduser -S -D -H -h "$data_dir" -s /sbin/nologin -G "$service_user" "$service_user"
  fi
  created_user=1
}

# Removes the account named $1.
remove_service_user() {
  if command -v userdel >/dev/null; then
    userdel "$1"
  else
    deluser "$1"
  fi
}

# The command-line entry point of the tree in $1: src/server/cli.ts, or in earlier releases
# server/cli.ts, server/cli.js and then server/node.js.
app_entry() {
  for entry in src/server/cli.ts server/cli.ts server/cli.js server/node.js; do
    if [ -f "$1/$entry" ]; then say "$entry"; return; fi
  done
  say server/node.js
}

write_launcher() {
  mkdir -p "$bin_dir"
  entry=$(app_entry "$prefix/app")
  cat > "$launcher" <<EOF
#!/bin/sh
# Starts the µSwarm node installed in $prefix with the options in $config_file.
set -eu
CONFIG="$config_file"
if [ -r "\$CONFIG" ]; then
  set -a
  . "\$CONFIG"
  set +a
fi
# Deprecated, read for one release only: an option still spelled with the earlier name's prefix
# is taken as its USWARM_<NAME>, which wins where both are set.
old_options=""
for name in \$(env | sed -n 's/^SIDECAR_\([A-Z][A-Z0-9_]*\)=.*/\1/p'); do
  old_options="\$old_options SIDECAR_\$name"
  if ! env | grep -q "^USWARM_\$name="; then
    eval "USWARM_\$name=\\\${SIDECAR_\$name}; export USWARM_\$name"
  fi
done
if [ -n "\$old_options" ]; then
  echo "$NAME: rename these options USWARM_<NAME> in \$CONFIG; the old spelling stops working in the next release:\$old_options" >&2
fi
# A command that talks to the running node (uswarm status, models, config, keys, chat, doctor) gets
# none of the node's options, only the address of its page; a --url given here still wins.
case "\${1-}" in
  status|models|config|keys|chat|doctor)
    cmd=\$1; shift
    set -- "\$cmd" --url "http://127.0.0.1:\${USWARM_PORT:-8000}" "\$@"
    exec "$node_path" "$prefix/app/$entry" "\$@" ;;
  version|help|--help|-h|--version|-v)
    exec "$node_path" "$prefix/app/$entry" "\$@" ;;
esac
# Options given on the command line come last, so they win over the file.
if [ "\${USWARM_IROH_RELAYS+set}" = set ]; then set -- --iroh-relays "\$USWARM_IROH_RELAYS" "\$@"; fi
if [ "\${USWARM_NOSTR_RELAYS+set}" = set ]; then set -- --nostr-relays "\$USWARM_NOSTR_RELAYS" "\$@"; fi
if [ -n "\${USWARM_PORT-}" ]; then set -- --port "\$USWARM_PORT" "\$@"; fi
if [ -n "\${USWARM_LEND_GPU-}" ]; then set -- --lend-gpu "\$USWARM_LEND_GPU" "\$@"; fi
if [ -n "\${USWARM_NICKNAME-}" ]; then set -- --nickname "\$USWARM_NICKNAME" "\$@"; fi
set -f
for engine in \${USWARM_ENGINES-}; do set -- --engine "\$engine" "\$@"; done
for model in \${USWARM_SHARE-}; do set -- --share "\$model" "\$@"; done
set +f
exec "$node_path" "$prefix/app/$entry" --data-dir "$data_dir" "\$@"
EOF
  chmod 755 "$launcher"
}

# Created once: an existing file is the owner's and is left as it is.
write_config() {
  mkdir -p "$config_dir"
  if [ -e "$config_file" ]; then return; fi
  created_config=1
  (
    # May hold the engines' keys.
    umask 077
    cat > "$config_file" <<EOF
# Options for the µSwarm node, read by $launcher each time it starts.
# Shell syntax: NAME="value". Restart the service after a change.
#
# A value set here is applied at every start and replaces what the Settings page saved.
# Leave a line commented out to manage that setting from the page.

# Name peers see for this node.
#USWARM_NICKNAME="my-server"

# Lend this machine's GPU to GPU Pools: off, friends (paired devices & groups), or public.
#USWARM_LEND_GPU="friends"

# Inference servers (OpenAI-compatible base URLs), separated by spaces.
#USWARM_ENGINES="http://localhost:11434/v1"

# Models to offer to peers, by the name their engine reports, separated by spaces. Every
# model is private until it is shared here or in the page. This machine's own models are the
# ones marked "owned_by": "local" at http://localhost:8000/v1/models.
#USWARM_SHARE="qwen2.5:0.5b"

# Port of the page and the API. They listen on 127.0.0.1 only and have no authentication:
# reach a remote node through an SSH tunnel (ssh -L 8000:localhost:8000 <server>), never
# by putting it on a public interface.
#USWARM_PORT="8000"

# Relays, comma separated. An empty value joins none.
#USWARM_NOSTR_RELAYS="wss://nos.lol,wss://relay.primal.net"
#USWARM_IROH_RELAYS=""

# Keys of the engines that need one, each as <engine url>=<key>, separated by spaces. Each key
# is sent to its own engine only, which must be one of USWARM_ENGINES or of the engines the
# page chose. Keys set here are saved and replace the page's, engine by engine.
#USWARM_ENGINE_KEYS="https://engine.example/v1=<key>"
EOF
  )
  if [ "$scope" = system ]; then
    chgrp "$service_user" "$config_file"
    chmod 640 "$config_file"
  fi
}

write_systemd_system_unit() {
  cat > "$service_file" <<EOF
[Unit]
Description=µSwarm node
Documentation=https://github.com/bradAGI/uswarm
After=network-online.target
Wants=network-online.target

[Service]
User=$service_user
Group=$service_user
ExecStart="$launcher"
Restart=on-failure
RestartSec=5
# Creates $data_dir for the service user; with the rest of the file system
# read-only it is the one place the node can write.
StateDirectory=$NAME
StateDirectoryMode=0700
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true
PrivateTmp=true
PrivateDevices=true
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictSUIDSGID=true
LockPersonality=true
# MemoryDenyWriteExecute is left out on purpose: the JavaScript engine compiles at run time.

[Install]
WantedBy=multi-user.target
EOF
}

write_systemd_user_unit() {
  mkdir -p "$(dirname "$service_file")"
  cat > "$service_file" <<EOF
[Unit]
Description=µSwarm node
Documentation=https://github.com/bradAGI/uswarm

[Service]
ExecStart="$launcher"
Restart=on-failure
RestartSec=5
NoNewPrivileges=true

[Install]
WantedBy=default.target
EOF
}

write_launchd_agent() {
  mkdir -p "$(dirname "$service_file")" "$(dirname "$log_file")"
  cat > "$service_file" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LAUNCHD_LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$launcher</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>ProcessType</key>
  <string>Background</string>
  <key>StandardOutPath</key>
  <string>$log_file</string>
  <key>StandardErrorPath</key>
  <string>$log_file</string>
</dict>
</plist>
EOF
}

# Writes the service and, unless told not to, enables it and starts the new version.
install_service() {
  case "$service_kind" in
    systemd-system|systemd-user)
      if ! command -v systemctl >/dev/null; then
        service_kind=none
        say "No systemd here, so no service was installed. Have your init system run: $launcher"
        return
      fi
      if [ "$service_kind" = systemd-system ]; then
        write_systemd_system_unit
        ctl="systemctl"
      else
        write_systemd_user_unit
        ctl="systemctl --user"
      fi
      if [ "$opt_no_start" -eq 1 ] || ! service_manager_running; then
        say "The service was written to $service_file but not started."
        say "Start it with: $ctl daemon-reload && $ctl enable --now $SYSTEMD_UNIT"
        return
      fi
      $ctl daemon-reload
      $ctl enable "$SYSTEMD_UNIT"
      $ctl restart "$SYSTEMD_UNIT"
      say "The service is running: $ctl status $SYSTEMD_UNIT"
      if [ "$service_kind" = systemd-user ]; then
        say "It stops when you log out unless lingering is on: loginctl enable-linger $(id -un)"
      fi
      ;;
    launchd)
      write_launchd_agent
      if [ "$opt_no_start" -eq 1 ]; then
        say "The agent was written to $service_file but not loaded."
        say "Load it with: launchctl bootstrap $(launchd_domain) $service_file"
        return
      fi
      if launchd_loaded "$LAUNCHD_LABEL"; then launchctl bootout "$(launchd_domain)/$LAUNCHD_LABEL"; fi
      launchctl bootstrap "$(launchd_domain)" "$service_file"
      say "The agent is loaded and starts at login; its log is $log_file"
      ;;
  esac
}

# Stops and disables the service of kind $1, named $2 (systemd) or labeled $3 (launchd).
stop_service() {
  case "$1" in
    systemd-system)
      if service_manager_running; then systemctl disable --now "$2"; fi
      ;;
    systemd-user)
      if service_manager_running; then systemctl --user disable --now "$2"; fi
      ;;
    launchd)
      if launchd_loaded "$3"; then launchctl bootout "$(launchd_domain)/$3"; fi
      ;;
  esac
}

# Has systemd forget the removed units of the kind $1.
reload_units() {
  case "$1" in
    systemd-system) if service_manager_running; then systemctl daemon-reload; fi ;;
    systemd-user) if service_manager_running; then systemctl --user daemon-reload; fi ;;
  esac
}

# Sets previous to the manifest of an install made under the earlier name, if there is
# one. Its launcher names the prefix it was installed in, which may not have been the default.
find_previous() {
  previous=""
  previous_prefix=$old_prefix
  old_launcher=0
  if [ -f "$compat_launcher" ] && grep -q '^# Starts the .* node installed in /' "$compat_launcher"; then
    old_launcher=1
    named=$(sed -n 's|^# Starts the .* node installed in \(/.*\) with the options in .*$|\1|p' "$compat_launcher")
    if [ -n "$named" ]; then previous_prefix=$named; fi
  fi
  if [ -f "$previous_prefix/manifest" ] && ! grep -Fxq "name $NAME" "$previous_prefix/manifest"; then
    previous=$previous_prefix/manifest
  elif [ "$old_launcher" -eq 1 ] || [ -e "$old_service_file" ]; then
    die "an install under the name $OLD_NAME was found ($compat_launcher or $old_service_file),
but not the manifest in $previous_prefix that lists its files. Remove it with its own
install.sh --uninstall, which keeps your data in $old_data_dir, then run this script again."
  fi
}

# Moves the install find_previous found to this one: its service stops, its options file moves
# here unchanged, and the rest of what its manifest lists is removed, as its own uninstall would.
# Its data directory is moved after, by move_data, and the account it ran as is replaced there.
migrate_previous() {
  old_manifest=$work/previous-manifest
  cp "$previous" "$old_manifest"
  say "Moving the install in $previous_prefix from the name $OLD_NAME to $NAME"
  # Its service goes first, so that two nodes never run on one data directory.
  while read -r kind value; do
    if [ "$kind" = service ]; then
      stop_service "$value" "$OLD_SYSTEMD_UNIT" "$OLD_LAUNCHD_LABEL" || say "Could not stop the $OLD_NAME service; its unit is removed all the same"
    fi
  done < "$old_manifest"
  # The account it ran as is removed once the data has a new owner, if that install created it.
  if grep -Fxq "user $OLD_NAME" "$old_manifest"; then created_old_user=1; fi
  if [ -f "$old_config_file" ] && [ ! -e "$config_file" ]; then
    mkdir -p "$config_dir"
    mv "$old_config_file" "$config_file"
    moved_config=1
    if grep -Fxq "file $old_config_file" "$old_manifest"; then created_config=1; fi
    say "Moved the options in $old_config_file to $config_file"
  fi
  while read -r kind value; do
    case "$kind" in
      file)
        # An options file that was not moved is the owner's, and stays.
        if [ "$value" = "$old_config_file" ] && [ "$moved_config" -eq 0 ]; then continue; fi
        rm -f -- "$value" ;;
      dir) if [ -d "$value" ] && [ -z "$(ls -A -- "$value")" ]; then rmdir -- "$value"; fi ;;
    esac
  done < "$old_manifest"
  if [ -f "$old_config_file" ]; then say "$old_config_file was left in place, since $config_file already exists"; fi
  while read -r kind value; do
    if [ "$kind" = service ]; then reload_units "$value"; fi
  done < "$old_manifest"
  if [ "$previous_prefix" != "$prefix" ]; then rm -rf -- "$previous_prefix"; fi
}

# Moves the data directory of the earlier name to this install's, once: the identity key, the
# credit ledger, the receipts and the settings move together, by one rename, so the node comes
# up with the same peer id. Nothing may run on it meanwhile, so this install's own service is
# stopped first (a moved install's was stopped by migrate_previous). A data directory already in
# the new place is the node's, and the old one is then left as it is.
move_data() {
  [ -d "$old_data_dir" ] || return 0
  if [ -f "$data_dir/identity.json" ]; then
    say "$old_data_dir was left in place, since $data_dir already exists"
    return
  fi
  if [ -f "$manifest" ] && grep -Fxq "name $NAME" "$manifest"; then
    while read -r kind value; do
      if [ "$kind" = service ]; then
        stop_service "$value" "$SYSTEMD_UNIT" "$LAUNCHD_LABEL" || die "could not stop $SYSTEMD_UNIT before moving $old_data_dir; stop the running node and retry"
      fi
    done < "$manifest"
  fi
  if [ -e "$data_dir" ]; then
    set_aside="$data_dir.set-aside-$(date +%s)"
    mv "$data_dir" "$set_aside"
    say "Set aside empty or uninitialized $data_dir to $set_aside"
  fi
  mkdir -p "$(dirname "$data_dir")"
  mv "$old_data_dir" "$data_dir"
  say "Moved the data in $old_data_dir to $data_dir"
}

# One line per thing this script created, which is all that uninstall removes.
write_manifest() {
  {
    # Tells this install from one made under the earlier name.
    say "name $NAME"
    if [ "$scope" = system ]; then say "account $service_user"; fi
    say "file $launcher"
    if [ "$created_config" -eq 1 ]; then
      say "file $config_file"
      say "dir $config_dir"
    fi
    if [ "$service_kind" != none ]; then
      say "service $service_kind"
      say "file $service_file"
    fi
    if [ "$service_kind" = launchd ]; then say "file $log_file"; fi
    if [ "$created_user" -eq 1 ]; then say "user $service_user"; fi
    # The earlier name's account, when it could not be removed, so that --uninstall still does.
    if [ "$created_old_user" -eq 1 ] && id "$OLD_NAME" >/dev/null 2>&1; then say "user $OLD_NAME"; fi
  } > "$manifest"
}

run_install() {
  find_node
  if [ -d "$prefix" ] && [ -n "$(ls -A "$prefix")" ] && [ ! -f "$manifest" ]; then
    die "$prefix exists and was not created by this script; choose another --prefix"
  fi
  work=$(mktemp -d)
  trap 'rm -rf -- "$work"' EXIT INT TERM
  if [ -n "$opt_source" ]; then
    source_dir=$(local_source)
  else
    source_dir=$work/release
    fetch_release "$source_dir"
  fi

  # What this script created on an earlier run is still this script's to remove, and the
  # account it chose then still runs the node.
  # The account is always uswarm now. The earlier name's account, which the previous version of
  # this script kept running a moved install, gives way to it once the data is uswarm's.
  created_user=0
  created_old_user=0
  created_config=0
  moved_config=0
  service_user=$SERVICE_USER
  find_previous
  if [ -z "$previous" ] && [ -f "$manifest" ]; then
    if grep -Fxq "user $service_user" "$manifest"; then created_user=1; fi
    if grep -Fxq "user $OLD_NAME" "$manifest"; then created_old_user=1; fi
    if grep -Fxq "file $config_file" "$manifest"; then created_config=1; fi
  fi

  mkdir -p "$prefix"
  # The new files are complete before anything of an earlier install is touched.
  install_app "$source_dir"
  if [ -n "$previous" ]; then migrate_previous; fi
  move_data
  if [ "$scope" = system ]; then
    create_service_user
    # The options file is readable by the account that runs the node, a moved one as a new one.
    if [ -f "$config_file" ]; then chgrp "$service_user" "$config_file"; fi
    mkdir -p "$data_dir"
    # Avoid following symlinks or multi-link hardlinks when setting ownership on a re-install.
    chown -h "$service_user:$service_user" "$data_dir"
    find "$data_dir" \( -type d -o \( -type f -links 1 \) \) -exec chown -h "$service_user:$service_user" {} +
    chmod 700 "$data_dir"
    if [ "$created_old_user" -eq 1 ] && id "$OLD_NAME" >/dev/null 2>&1; then
      if remove_service_user "$OLD_NAME"; then created_old_user=0; else say "Could not remove the account $OLD_NAME; --uninstall removes it"; fi
    fi
  fi
  # The command of the earlier name goes, and with it the one the previous version of this
  # script left to run uswarm: there is one command now.
  rm -f -- "$compat_launcher"
  write_launcher
  write_config
  install_service
  write_manifest

  say ""
  say "µSwarm is installed in $prefix"
  say "  Start by hand:  $launcher"
  say "  Options:        $config_file"
  say "  Data:           $data_dir"
  say "  Remove:         sh $prefix/install.sh --uninstall"
  case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *) say "$bin_dir is not on your PATH; add it to run '$NAME' by name." ;;
  esac
  say "The page and API answer on http://localhost:8000 of this machine only. From elsewhere,"
  say "use an SSH tunnel: ssh -L 8000:localhost:8000 <this machine>"
}

run_uninstall() {
  if [ -f "$manifest" ]; then
    # A manifest without this install's name was written under the earlier one, with its names.
    if grep -Fxq "name $NAME" "$manifest"; then
      unit=$SYSTEMD_UNIT label=$LAUNCHD_LABEL
    else
      unit=$OLD_SYSTEMD_UNIT label=$OLD_LAUNCHD_LABEL
    fi
    # The service goes first, so nothing is running from the files while they are removed.
    while read -r kind value; do
      if [ "$kind" = service ]; then stop_service "$value" "$unit" "$label"; fi
    done < "$manifest"
    while read -r kind value; do
      case "$kind" in
        file) rm -f -- "$value" ;;
        dir) if [ -d "$value" ] && [ -z "$(ls -A -- "$value")" ]; then rmdir -- "$value"; fi ;;
        user) remove_service_user "$value" ;;
      esac
    done < "$manifest"
    if grep -Fxq 'service systemd-system' "$manifest" && service_manager_running; then systemctl daemon-reload; fi
    rm -rf -- "$prefix"
    say "µSwarm was removed from $prefix"
  else
    say "µSwarm is not installed in $prefix"
  fi
  if [ "$opt_purge" -eq 1 ]; then
    rm -rf -- "$data_dir"
    say "Its data in $data_dir was removed"
  elif [ -d "$data_dir" ]; then
    say "Its data is still in $data_dir; --uninstall --purge removes that too"
  fi
  if [ -d "$old_data_dir" ]; then say "Data kept under the earlier name is still in $old_data_dir"; fi
}

# Everything runs from here, so a download cut short defines functions and does nothing.
main() {
  opt_version=""
  opt_ref=""
  opt_repo=$DEFAULT_REPO
  opt_source=""
  opt_prefix=""
  opt_no_start=0
  opt_uninstall=0
  opt_purge=0
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --version|--ref|--repo|--source|--prefix)
        [ "$#" -ge 2 ] || die "$1 needs a value"
        case "$1" in
          --version) opt_version=$2 ;;
          --ref) opt_ref=$2 ;;
          --repo) opt_repo=$2 ;;
          --source) opt_source=$2 ;;
          --prefix) opt_prefix=$2 ;;
        esac
        shift 2
        ;;
      --no-start) opt_no_start=1; shift ;;
      --uninstall) opt_uninstall=1; shift ;;
      --purge) opt_purge=1; shift ;;
      --help) usage; exit 0 ;;
      *) usage >&2; die "unknown option: $1" ;;
    esac
  done
  if [ -n "$opt_version" ] && [ -n "$opt_ref" ]; then die "give --version or --ref, not both"; fi
  if [ "$opt_purge" -eq 1 ] && [ "$opt_uninstall" -eq 0 ]; then die "--purge only goes with --uninstall"; fi
  repo=$opt_repo
  if [ -n "$opt_ref" ]; then
    fetch_ref=$opt_ref
  else
    fetch_ref=refs/tags/${opt_version:-$DEFAULT_VERSION}
  fi

  umask 022
  layout
  if [ "$opt_uninstall" -eq 1 ]; then run_uninstall; else run_install; fi
}

main "$@"
