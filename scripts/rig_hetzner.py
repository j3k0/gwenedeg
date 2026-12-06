#!/usr/bin/env python3
"""Rent a Hetzner server-auction box for scripts/rig_bench.py, run it, fetch the results, cancel the box.

  scripts/rig_hetzner.py find [--cpu REGEX]                      auction offers (AMD by default), cheapest first
  scripts/rig_hetzner.py order NAME PRODUCT --cpu TEXT --max-hourly EUR --max-monthly EUR --key-fp FP [--dry-run]
  scripts/rig_hetzner.py wait NAME                               the order's own transaction -> server number, IP, billing
  scripts/rig_hetzner.py install NAME                            rescue -> Debian (installimage), reboot, packages
  scripts/rig_hetzner.py run NAME --rev SHA [--steps ...]        clone at SHA, start rig_bench.py (detached), return
  scripts/rig_hetzner.py status NAME                             the run: alive?, steps done, last log lines
  scripts/rig_hetzner.py fetch NAME                              results -> bench/rigs/NAME/, checked
  scripts/rig_hetzner.py cancel NAME [--abandon-results]         cancel that box (only after a good fetch)

Credentials: the Robot web-service user and password from an env file (--env, default $HETZNER_ENV or
/etc/hetzner.env: HETZNER_FOVEA_WEB_SERVICE_USER / _PASSWORD). They are never printed, logged, or sent to the box: the
box only gets the SSH key whose fingerprint (Robot -> Key management) is passed to order.

Safety: one state file per NAME (--state-dir) and one order per NAME (a used NAME is refused: pick a fresh one), one box
at a time (an order is refused while another NAME's box is not cancelled, unless --allow-second), the prices checked with
the IPv4 add-on included (hourly and the monthly cap: what a box costs if it cannot be cancelled at once), an exclusive
lock around order and cancel, the order intent written before the POST and the transaction id right after it. The server number comes only from that transaction's own
response; cancel refuses unless the server's number and IP still match it (never from a list: the account holds other
servers), and unless fetch has checked the results (or --abandon-results). Python stdlib only.
"""
import argparse
import base64
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://robot-ws.your-server.de"
PKGS = "build-essential git cmake python3 python3-venv python3-numpy fio dmidecode rsync numactl"
NEEDED = ["hw", "models", "build", "smoke", "test", "gwenedeg", "serve", "llamacpp", "ikllama", "recipes"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def creds(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r'\s*(\w+)\s*=\s*"?(.*?)"?\s*$', line)
        if m:
            env[m[1]] = m[2]
    return env["HETZNER_FOVEA_WEB_SERVICE_USER"], env["HETZNER_FOVEA_WEB_SERVICE_PASSWORD"]


def robot(a, method, path, data=None):
    """(status, json): the web service; errors come back as their status and body, not exceptions."""
    u, p = creds(a.env)
    body = urllib.parse.urlencode(data, doseq=True).encode() if data is not None else None
    req = urllib.request.Request(API + path, data=body, method=method)
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{u}:{p}".encode()).decode())
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, None


class State:
    def __init__(self, a, name):
        self.path = Path(a.state_dir) / f"{name}.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {"name": name}

    def save(self, **kw):
        self.d.update(kw)
        self.d.setdefault("log", []).append({"t": now(), **{k: v for k, v in kw.items() if k != "log"}})
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1) + "\n")
        os.replace(tmp, self.path)  # (a crash leaves the old or the new file, never half of one)


def locked(a):
    Path(a.state_dir).mkdir(parents=True, exist_ok=True)
    f = open(Path(a.state_dir) / ".lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another order / cancel is running (lock held)")
    return f


def ssh(a, st, cmd, timeout=600, check=True):
    kh = Path(a.state_dir) / f"{st.d['name']}.known_hosts"
    args = ["ssh", "-i", a.ssh_key, "-o", f"UserKnownHostsFile={kh}", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=30", f"root@{st.d['server_ip']}", cmd]
    r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        sys.exit(f"ssh failed ({r.returncode}): {cmd[:80]}\n{r.stderr[-800:]}")
    return r


def wait_ssh(a, st, want_host=None, minutes=20):
    for _ in range(minutes * 6):
        try:
            r = ssh(a, st, "hostname", timeout=30, check=False)
            if r.returncode == 0 and (want_host is None or r.stdout.strip() == want_host):
                return r.stdout.strip()
        except subprocess.TimeoutExpired:
            pass
        time.sleep(10)
    sys.exit(f"no ssh to {st.d['server_ip']} after {minutes} min")


# ---- commands

def cmd_find(a):
    s, d = robot(a, "GET", "/order/server_market/product")
    if s != 200:
        sys.exit(f"product list: {s} {d}")
    rows = [x["product"] for x in d if re.search(a.cpu, x["product"]["cpu"])]
    for p in sorted(rows, key=lambda p: float(p["price_hourly"] or 9e9)):
        print(f"{p['id']}  {p['cpu']:<24} {p['memory_size']:>4} GB  {p['hdd_text'][:34]:<34} {p['price_hourly']:>7} EUR/h "
              f"(cap {p['price']}/mo, setup {p['price_setup']})  {p['datacenter']}")


def cmd_order(a):
    lock = locked(a)  # noqa: F841 (held until exit)
    st = State(a, a.name)
    if st.path.exists() and not a.dry_run:  # (a reused NAME would mix two boxes' numbers, IPs and cancel flags)
        sys.exit(f"{a.name} was used before ({st.path}, stage {st.d.get('stage')}): one order per NAME, pick a fresh one")
    live = [f.stem for f in Path(a.state_dir).glob("*.json")
            if f.stem != a.name and (lambda d: d.get("transaction_id") and not d.get("cancelled")
                                     and d.get("stage") not in ("order-failed", "order-cancelled-by-hetzner"))(json.loads(f.read_text()))]
    if live and not a.allow_second:
        sys.exit(f"not cancelled yet: {', '.join(live)}: one box at a time (--allow-second to override)")
    s, d = robot(a, "GET", f"/order/server_market/product/{a.product}")
    if s != 200:
        sys.exit(f"product {a.product}: {s} {d} (sold or gone: run find again)")
    p = d["product"]
    if a.cpu not in p["cpu"]:
        sys.exit(f"product {a.product} is a {p['cpu']}, not a {a.cpu}")
    loc = p["datacenter"].split("-")[0]
    ip4 = [pr for ad in p.get("orderable_addons") or [] if ad.get("id") == "primary_ipv4"
           for pr in ad.get("prices", []) if pr.get("location") == loc]
    if not ip4:
        sys.exit(f"product {a.product}: no primary_ipv4 price for {loc}: cannot check the total")
    hourly = float(p["price_hourly"]) + float(ip4[0]["price"]["hourly_net"])
    monthly = float(p["price"]) + float(ip4[0]["price"]["net"])
    setup = float(p["price_setup"] or 0) + float(ip4[0]["price_setup"]["net"] or 0)
    if hourly > a.max_hourly or monthly > a.max_monthly or setup > 0:
        sys.exit(f"product {a.product} + IPv4: {hourly:.4f} EUR/h, cap {monthly:.2f} EUR/month, setup {setup:.2f}: "
                 f"above --max-hourly {a.max_hourly} / --max-monthly {a.max_monthly}, or a setup fee")
    order = {"product_id": str(a.product), "authorized_key[]": [a.key_fp], "addon[]": ["primary_ipv4"]}
    s, dry = robot(a, "POST", "/order/server_market/transaction", dict(order, test="true"))
    if s != 201:
        sys.exit(f"dry run refused: {s} {dry}")
    print(f"product {p['id']}: {p['cpu']}, {p['memory_size']} GB, {p['hdd_text']}, {p['datacenter']}; with IPv4 "
          f"{hourly:.4f} EUR/h, cap {monthly:.2f} EUR/month (the worst case if it cannot be cancelled at once), no setup fee")
    if a.dry_run:
        print(f"dry run accepted (transaction status {dry['transaction']['status']}): nothing ordered")
        return
    st.save(stage="ordering", product=p, product_id=p["id"], hourly_with_ipv4=hourly, monthly_cap_with_ipv4=monthly,
            dry_run=dry["transaction"].get("product"))
    s, d = robot(a, "POST", "/order/server_market/transaction", order)  # the real order
    if s != 201:
        st.save(stage="order-failed", order_error={"status": s, "body": d})
        sys.exit(f"order refused: {s} {d}")
    t = d["transaction"]
    st.save(stage="ordered", transaction_id=t["id"], transaction_status=t["status"])
    print(f"ordered: transaction {t['id']} ({t['status']}); next: wait {a.name}")


def cmd_wait(a):
    st = State(a, a.name)
    tid = st.d.get("transaction_id") or sys.exit("no transaction in the state")
    for _ in range(a.minutes * 2):
        s, d = robot(a, "GET", f"/order/server_market/transaction/{tid}")
        t = (d or {}).get("transaction", {})
        if s == 200 and t.get("status") == "ready" and t.get("server_number"):
            break
        if t.get("status") == "cancelled":
            st.save(stage="order-cancelled-by-hetzner")
            sys.exit(f"transaction {tid} cancelled by Hetzner")
        time.sleep(30)
    else:
        sys.exit(f"transaction {tid} not ready after {a.minutes} min (status {t.get('status')}); run wait again")
    num, ip = t["server_number"], t["server_ip"]
    st.save(stage="delivered", server_number=num, server_ip=ip)  # (from this order's own transaction only)
    s, srv = robot(a, "GET", f"/server/{num}")
    s2, canc = robot(a, "GET", f"/server/{num}/cancellation")
    srv, canc = (srv or {}).get("server", {}), (canc or {}).get("cancellation", {})
    if srv.get("server_ip") != ip:
        sys.exit(f"server {num}: IP {srv.get('server_ip')} != the transaction's {ip}: stop, check by hand")
    st.save(paid_until=srv.get("paid_until"), earliest_cancellation_date=canc.get("earliest_cancellation_date"),
            reservation_possible=canc.get("reservation_possible"))
    print(f"server {num} {ip}: paid_until {srv.get('paid_until')}, earliest cancellation "
          f"{canc.get('earliest_cancellation_date')}")
    if not canc.get("earliest_cancellation_date"):
        st.save(cancel_today=None)
        sys.exit(f"WARNING: no earliest cancellation date ({s2}): the billing is unknown. No second box without JC's go.")
    # Robot's dates are German local dates (after 23:00 UTC in winter it is already tomorrow there)
    if canc["earliest_cancellation_date"] > datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d"):
        st.save(cancel_today=False)
        sys.exit("WARNING: it cannot be cancelled today: the cost is then not hourly (up to the monthly cap). "
                 "No second box without JC's go.")
    st.save(cancel_today=True)


def cmd_install(a):
    st = State(a, a.name)
    host = f"rig-{a.name}"
    wait_ssh(a, st)
    pre = ssh(a, st, "hostname; test -e /autosetup && echo AUTOSETUP; test -d /sys/firmware/efi && echo EFI; "
                     "ls /root/.oldroot/nfs/images/; ls /root/.ssh/; lsblk -dno NAME,TYPE,SIZE").stdout
    if pre.splitlines()[0] != "rescue":
        sys.exit(f"not in the rescue system (hostname {pre.splitlines()[0]}): refusing to install over it")
    if "AUTOSETUP" in pre:
        sys.exit("/autosetup exists: installimage would ignore our options")
    imgs = sorted(re.findall(r"^(Debian-13\d\d-trixie-amd64-base\.tar\.\w+)$", pre, re.M)) or \
        sorted(re.findall(r"^(Debian-12\d\d-bookworm-amd64-base\.tar\.\w+)$", pre, re.M))
    keys = "/root/.ssh/robot_user_keys" if "robot_user_keys" in pre else "/root/.ssh/authorized_keys"
    disk = (re.findall(r"^(nvme\d+n1)\s+disk", pre, re.M) or re.findall(r"^(sd[a-z])\s+disk", pre, re.M))[:1]
    if not imgs or not disk:
        sys.exit(f"no Debian image or no disk:\n{pre}")
    parts = ("/boot/efi:esp:256M," if "EFI" in pre else "") + "/boot:ext3:1G,/:ext4:all"
    cmd = (f"/root/.oldroot/nfs/install/installimage -a -r no -d {disk[0]} -p {parts} "
           f"-i /root/.oldroot/nfs/images/{imgs[-1]} -n {host} -K {keys}")
    st.save(stage="installing", install_cmd=cmd)
    r = ssh(a, st, cmd + " 2>&1 | tail -20", timeout=1800, check=False)
    if "INSTALLATION COMPLETE" not in r.stdout:
        sys.exit(f"installimage did not complete:\n{r.stdout[-1500:]}")
    ssh(a, st, "reboot", check=False, timeout=30)
    (Path(a.state_dir) / f"{a.name}.known_hosts").unlink(missing_ok=True)  # (a new system, a new host key)
    time.sleep(60)
    wait_ssh(a, st, want_host=host)
    ssh(a, st, f"export DEBIAN_FRONTEND=noninteractive; apt-get -qq update && apt-get -qq install -y {PKGS} >/dev/null",
        timeout=1800)
    st.save(stage="installed", image=imgs[-1], disk=disk[0])
    print(f"installed {imgs[-1]} on {disk[0]}; packages: {PKGS}")


def cmd_run(a):
    st = State(a, a.name)
    rb = "/root/gwenedeg"
    ssh(a, st, f"test -d {rb}/.git || git clone -q {a.repo} {rb}; cd {rb} && git fetch -q origin && git checkout -q {a.rev}",
        timeout=900)
    out = f"bench/rigs/{a.name}"
    # (cd on its own: "cd X && cmd > log &" backgrounds a subshell that keeps ssh's output open, and ssh never returns)
    cmd = (f"cd {rb} || exit 1; setsid nohup python3 scripts/rig_bench.py --out {out} --steps {a.steps} "
           f">> /root/rig-bench.log 2>&1 < /dev/null & echo $! > /root/rig-bench.pid")
    ssh(a, st, cmd)
    st.save(stage="running", rev=a.rev, steps=a.steps, run_started=now())
    print(f"started rig_bench.py at {a.rev} ({a.steps}); status {a.name} to follow")


def cmd_status(a):
    st = State(a, a.name)
    r = ssh(a, st, f"kill -0 $(cat /root/rig-bench.pid) 2>/dev/null && echo RUNNING || echo STOPPED; "
                   f"ls /root/gwenedeg/bench/rigs/{a.name}/ 2>/dev/null | grep json | tr '\\n' ' '; echo; "
                   "tail -5 /root/rig-bench.log; uptime", check=False)
    print(r.stdout)


def cmd_fetch(a):
    st = State(a, a.name)
    alive = ssh(a, st, "kill -0 $(cat /root/rig-bench.pid) 2>/dev/null && echo RUNNING || echo STOPPED").stdout.strip()
    if alive == "RUNNING":
        sys.exit("rig_bench.py is still running")
    dest = ROOT / "bench" / "rigs" / a.name
    dest.mkdir(parents=True, exist_ok=True)
    kh = Path(a.state_dir) / f"{a.name}.known_hosts"
    e = f"ssh -i {a.ssh_key} -o UserKnownHostsFile={kh} -o BatchMode=yes"
    r = subprocess.run(["rsync", "-a", "-e", e, f"root@{st.d['server_ip']}:/root/gwenedeg/bench/rigs/{a.name}/",
                        f"root@{st.d['server_ip']}:/root/rig-bench.log", str(dest) + "/"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"rsync failed: {r.stderr[-500:]}")
    missing, bad = [], []
    for s in NEEDED:
        f = dest / ("recipes.json" if s == "recipes" else f"{s}.json")
        if not f.exists():
            missing.append(f.name)
            continue
        try:
            json.loads(f.read_text())
        except ValueError:
            bad.append(f.name)
    if missing or bad or a.partial:
        st.save(fetched_ok=False, fetch_missing=missing, fetch_bad=bad)
        sys.exit(f"copied to {dest}; missing {missing}, unreadable {bad}: not checked, cancel stays refused")
    st.save(stage="fetched", fetched_ok=True)
    print(f"results in {dest}: every step's file present and readable")


def cmd_cancel(a):
    lock = locked(a)  # noqa: F841
    st = State(a, a.name)
    num, ip = st.d.get("server_number"), st.d.get("server_ip")
    if not num or not ip:
        sys.exit("no delivered server in the state (wait first)")
    if st.d.get("cancelled"):
        sys.exit(f"server {num} already cancelled ({st.d['cancelled']})")
    if not st.d.get("fetched_ok") and not a.abandon_results:
        sys.exit("the results were not fetched and checked: fetch first (or --abandon-results)")
    s, srv = robot(a, "GET", f"/server/{num}")
    srv = (srv or {}).get("server", {})
    if s != 200 or srv.get("server_ip") != ip or srv.get("server_number") != num:
        sys.exit(f"server {num}: {s}, IP {srv.get('server_ip')} vs the order's {ip}: refusing to cancel")
    s, c = robot(a, "GET", f"/server/{num}/cancellation")
    c = (c or {}).get("cancellation", {})
    if c.get("cancelled"):
        st.save(cancelled=now(), cancel_note="already cancelled in Robot")
        sys.exit("already cancelled in Robot")
    s, d = robot(a, "POST", f"/server/{num}/cancellation", {"cancellation_date": "now", "reserve_location": "false"})
    if s != 200:
        sys.exit(f"cancel refused: {s} {d}")
    st.save(stage="cancelled", cancelled=now(), cancellation=(d or {}).get("cancellation"))
    s, srv = robot(a, "GET", f"/server/{num}")
    print(f"server {num} cancelled (now); check: {s} {((srv or {}).get('server') or {}).get('cancelled', 'gone')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default=os.environ.get("HETZNER_ENV", "/etc/hetzner.env"))
    ap.add_argument("--state-dir", default=str(Path.home() / ".local" / "state" / "gwenedeg-rigs"))
    ap.add_argument("--ssh-key", default=str(Path.home() / ".ssh" / "id_rsa_4096"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("find")
    p.add_argument("--cpu", default="AMD")
    p = sub.add_parser("order")
    p.add_argument("name")
    p.add_argument("product", type=int)
    p.add_argument("--cpu", required=True, help="text the product's CPU must contain (e.g. 'Ryzen 7 7700')")
    p.add_argument("--max-hourly", type=float, required=True, help="EUR/h, the IPv4 add-on included")
    p.add_argument("--max-monthly", type=float, required=True, help="EUR/month cap, the IPv4 add-on included")
    p.add_argument("--allow-second", action="store_true", help="order while another box is not cancelled")
    p.add_argument("--key-fp", required=True, help="MD5 fingerprint of an SSH key stored in Robot")
    p.add_argument("--dry-run", action="store_true", help="the checks and Robot's test=true order only")
    p = sub.add_parser("wait")
    p.add_argument("name")
    p.add_argument("--minutes", type=int, default=60)
    for c in ("install", "status"):
        sub.add_parser(c).add_argument("name")
    p = sub.add_parser("fetch")
    p.add_argument("name")
    p.add_argument("--partial", action="store_true", help="copy what is there; does not count as checked")
    p = sub.add_parser("run")
    p.add_argument("name")
    p.add_argument("--rev", required=True)
    p.add_argument("--steps", default=",".join(NEEDED))
    p.add_argument("--repo", default="https://github.com/j3k0/gwenedeg")
    p = sub.add_parser("cancel")
    p.add_argument("name")
    p.add_argument("--abandon-results", action="store_true")
    a = ap.parse_args()
    {"find": cmd_find, "order": cmd_order, "wait": cmd_wait, "install": cmd_install, "run": cmd_run,
     "status": cmd_status, "fetch": cmd_fetch, "cancel": cmd_cancel}[a.cmd](a)


if __name__ == "__main__":
    main()
