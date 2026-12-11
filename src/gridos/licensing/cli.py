"""`gridos license keygen|issue|show` - vendor-side tooling. Keep private.key OFFLINE; ship only public.key with the product."""
from __future__ import annotations

import argparse
import json
import os
import time

from .editions import EDITIONS
from .manager import LicenseManager, issue, keygen, parse_public_key


def main(argv=None) -> int:
    p = argparse.ArgumentParser("gridos license")
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen", help="create an Ed25519 vendor key pair"); k.add_argument("--out-dir", default=".")
    i = sub.add_parser("issue", help="sign a licence token for one customer/edition")
    i.add_argument("--key", required=True, help="private.key file (hex)"); i.add_argument("--customer", required=True)
    i.add_argument("--edition", required=True, choices=EDITIONS); i.add_argument("--days", type=float, default=365)
    i.add_argument("--extra", default="", help="comma list of extra modules"); i.add_argument("--remove", default="", help="comma list of modules to withhold")
    i.add_argument("--hw", default="", help="bind to a hardware id"); i.add_argument("--max-nodes", type=int, default=0); i.add_argument("--out", default="-")
    s = sub.add_parser("show", help="verify a token and print what it unlocks")
    s.add_argument("token", help="token string or @file"); s.add_argument("--pubkey", required=True, help="public.key file or hex")
    a = p.parse_args(argv)
    if a.cmd == "keygen":
        os.makedirs(a.out_dir, exist_ok=True)
        priv, pub = keygen()
        pk = os.path.join(a.out_dir, "private.key")
        fd = os.open(pk, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(priv.hex())
        open(os.path.join(a.out_dir, "public.key"), "w").write(pub.hex())
        print(f"wrote {pk} (KEEP OFFLINE) and public.key (deploy via GRIDOS_LICENSE_PUBKEY_FILE)")
    elif a.cmd == "issue":
        priv = bytes.fromhex(open(a.key).read().strip())
        split = lambda x: [m for m in x.split(",") if m]
        tok = issue(priv, a.customer, a.edition, a.days, extra_modules=split(a.extra), removed_modules=split(a.remove), hw=a.hw, max_nodes=a.max_nodes)
        if a.out == "-":
            print(tok)
        else:
            open(a.out, "w").write(tok)
            print("wrote", a.out)
    else:
        tok = open(a.token[1:]).read().strip() if a.token.startswith("@") else a.token
        raw = open(a.pubkey).read() if os.path.exists(a.pubkey) else a.pubkey
        m = LicenseManager(tok, parse_public_key(raw), mode="enforced", clock=time.time)
        print(json.dumps(m.describe(), indent=2))
        return 0 if not m.state().error else 1
    return 0
