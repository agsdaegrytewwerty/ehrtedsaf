#!/usr/bin/env bash
set -euo pipefail
root=/opt/ComfyUI
port="${PORT:-8188}"
status_pid=""
cleanup() {
  if [ -n "$status_pid" ]; then kill "$status_pid" 2>/dev/null || true; wait "$status_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
KREA_PORT="$port" "$root/venv/bin/python" - <<'PY' &
import http.server,json,os,socket
class Server(http.server.ThreadingHTTPServer):
    address_family=socket.AF_INET6
    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6,socket.IPV6_V6ONLY,0)
        super().server_bind()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split('?')[0]!='/startup_status': self.send_error(503); return
        data=json.dumps({'label':'launch','ready':False,'detail':'Restoring lossless Krea weights'}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass
Server(('::',int(os.environ['KREA_PORT'])),Handler).serve_forever()
PY
status_pid="$!"
"$root/venv/bin/python" "$root/krea5080.py" restore

cleanup
status_pid=""
cd "$root"
exec "$root/venv/bin/python" main.py --listen 0.0.0.0,:: --port "$port" --disable-pinned-memory --reserve-vram 1.0 --disable-auto-launch --disable-api-nodes
