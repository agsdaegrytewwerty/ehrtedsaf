#!/usr/bin/env bash
set -euo pipefail
root=/opt/ComfyUI
model="$root/models/diffusion_models/krea2Sickanime_v10_fp8.safetensors"
port="${PORT:-8188}"
status_pid=""
cleanup() {
  if [ -n "$status_pid" ]; then kill "$status_pid" 2>/dev/null || true; wait "$status_pid" 2>/dev/null || true; fi
  if [ -n "${tmp:-}" ]; then rm -f "$tmp"; fi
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
        data=json.dumps({'label':'launch','ready':False,'detail':'Assembling verified Krea weights'}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(data)
    def log_message(self,*args):pass
Server(('::',int(os.environ['KREA_PORT'])),Handler).serve_forever()
PY
status_pid="$!"
mkdir -p "$(dirname "$model")"
if [ ! -f "$model" ]; then
  tmp="$model.assembling"
  cat /opt/projectswift-krea/parts/part00 /opt/projectswift-krea/parts/part01 > "$tmp"
  echo 'c8d8471f8b8b0f18107f122542f2959f7ff4cd5963e15ed2c0a83907da7ac1b2  '"$tmp" | sha256sum -c -
  mv "$tmp" "$model"
  tmp=""
fi
cleanup
status_pid=""
cd "$root"
exec "$root/venv/bin/python" main.py --listen 0.0.0.0,:: --port "$port" --disable-pinned-memory --reserve-vram 1.0 --disable-auto-launch --disable-api-nodes
