#!/usr/bin/env bash
# Install GRID-OS on a bare-metal host: venv under /opt/gridos, config under /etc/gridos, state under /var/lib/gridos, systemd units. Run as root. Idempotent.
set -euo pipefail
SRC="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
id gridos >/dev/null 2>&1 || useradd --system --home /var/lib/gridos --shell /usr/sbin/nologin gridos
install -d -o gridos -g gridos /var/lib/gridos /var/log/gridos
install -d /etc/gridos /opt/gridos
python3 -m venv /opt/gridos/venv
/opt/gridos/venv/bin/pip install --upgrade pip
/opt/gridos/venv/bin/pip install "$SRC[api]"
[ -f /etc/gridos/gridos.toml ] || install -m 640 -o root -g gridos "$SRC/configs/gridos.toml" /etc/gridos/gridos.toml
[ -f /etc/gridos/gridos.env ] || { install -m 640 -o root -g gridos /dev/null /etc/gridos/gridos.env; echo "GRIDOS_SECRET=CHANGE-ME-32+-random-bytes" >> /etc/gridos/gridos.env; echo "GRIDOS_ADMIN_PASSWORD=CHANGE-ME" >> /etc/gridos/gridos.env; echo "edit /etc/gridos/gridos.env before starting"; }
/opt/gridos/venv/bin/gridos config-check /etc/gridos/gridos.toml >/dev/null
install -m 644 "$SRC"/ci/systemd/gridos-api.service "$SRC"/ci/systemd/gridos-hil.service /etc/systemd/system/
systemctl daemon-reload
echo "installed. start with: systemctl enable --now gridos-api gridos-hil"
