"""Compara la version web con app.py. Uso: python pruebas/comparar.py <chrome> <perfil temporal>"""
import http.server, subprocess, sys, threading, functools, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
listo = threading.Event()
class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript'}
    def log_message(self, *a): pass
    def do_POST(self):
        print(self.rfile.read(int(self.headers['Content-Length'])).decode()); self.send_response(204); self.end_headers(); listo.set()
s = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H); threading.Thread(target=s.serve_forever, daemon=True).start()
p = subprocess.Popen([sys.argv[1], '--headless=new', f'--user-data-dir={sys.argv[2]}', f'http://127.0.0.1:{s.server_port}/pruebas/{sys.argv[3] if len(sys.argv) > 3 else "comparar.html"}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('termino' if listo.wait(100) else 'SIN RESPUESTA en 100 s'); p.terminate(); s.shutdown()
