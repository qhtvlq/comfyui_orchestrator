#!/usr/bin/env python3
"""Let the orchestrator run until HH:MM (24 h, local time), then stop it cleanly: cancel the running job (its unfinished shots go back to pending, nothing is
marked failed), give it a few seconds to save, end the app's process, and unload every model from ComfyUI and Ollama (both servers stay up). Usage: setsid nohup python3 scripts/shutdown_at.py 23:20 > /tmp/shutdown_at.log 2>&1 &"""
import datetime, json, os, signal, sys, time, urllib.request
import psutil

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config.json")))
BASE = f"http://{CFG.get('host', '127.0.0.1')}:{CFG.get('port', 8777)}"


def call(path, method="GET"):
    req = urllib.request.Request(BASE + path, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.load(r)


def app_process():
    for c in psutil.net_connections(kind="tcp"):
        if c.status == "LISTEN" and c.laddr.port == CFG.get("port", 8777) and c.pid:
            p = psutil.Process(c.pid)
            if "orchestrator" in " ".join(p.cmdline()):          # never kill something else that happens to hold the port
                return p
    return None


hh, mm = map(int, sys.argv[1].split(":"))
deadline = datetime.datetime.combine(datetime.date.today(), datetime.time(hh, mm))
if deadline < datetime.datetime.now():
    deadline += datetime.timedelta(days=1)
print(f"{datetime.datetime.now():%F %T} waiting until {deadline:%F %T}", flush=True)
while (left := (deadline - datetime.datetime.now()).total_seconds()) > 0:
    time.sleep(min(30, left))
print(f"{datetime.datetime.now():%F %T} time is up: stopping the app", flush=True)
try:
    busy = call("/api/status").get("busy")
    print("busy:", busy, flush=True)
    for pr in call("/api/projects"):
        pid = pr["id"]
        for j in call(f"/api/projects/{pid}/jobs"):
            if j["status"] in ("queued", "running"):
                call(f"/api/projects/{pid}/jobs/{j['id']}/cancel", "POST"); print("cancelled job", pid, j["id"], j["kind"], flush=True)
        try:
            call(f"/api/projects/{pid}/cancel", "POST")           # a running chat / pipeline turn
        except Exception as e:  # noqa: BLE001
            print("cancel turn:", e, flush=True)
    for _ in range(20):                                          # let it finish saving
        time.sleep(3)
        if not call("/api/status").get("busy"):
            break
except Exception as e:  # noqa: BLE001
    print("could not talk to the app:", e, flush=True)
proc = app_process()
if proc:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(15)
    except psutil.TimeoutExpired:
        proc.kill()
    print(f"{datetime.datetime.now():%F %T} app stopped (pid {proc.pid})", flush=True)
else:
    print("the app was not running", flush=True)


def post_json(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=30).read()


try:                                                             # ComfyUI: drop its models and cached memory (the server keeps running)
    post_json(CFG.get("comfy_url", "http://localhost:8188").rstrip("/") + "/free", {"unload_models": True, "free_memory": True})
    print("ComfyUI models unloaded", flush=True)
except Exception as e:  # noqa: BLE001
    print("ComfyUI unload failed:", e, flush=True)
try:                                                             # Ollama: keep_alive 0 evicts a model at once
    ol = CFG.get("ollama_url", "http://localhost:11434").rstrip("/")
    for m in json.load(urllib.request.urlopen(ol + "/api/ps", timeout=15)).get("models", []):
        post_json(ol + "/api/generate", {"model": m["name"], "keep_alive": 0})
        print("Ollama model unloaded:", m["name"], flush=True)
except Exception as e:  # noqa: BLE001
    print("Ollama unload failed:", e, flush=True)
