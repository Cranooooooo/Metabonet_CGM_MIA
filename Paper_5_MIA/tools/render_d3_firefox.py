#!/usr/bin/env python3
"""Render a D3 figure page to vector PDF + PNG with headless Firefox (for the cluster, which has no Chrome).

    python3 tools/render_d3_firefox.py figs/d3/fig3_clinical.html figs/publication/fig3_clinical 692 416

Same arguments as tools/render_d3_figure.sh. The PDF page size comes from the page's own
@page rule (read from the HTML) and the PNG is a 3x screenshot of a W x H CSS-pixel window,
as in the Chrome script. Firefox is driven through its built-in Marionette protocol, so
nothing has to be installed. Arial is not installed here; fontconfig substitutes Liberation
Sans, which has the same metrics as Arial, so text widths and the layout are unchanged but the glyph shapes
differ slightly from a Mac render.
"""
import base64, json, re, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path


class Marionette:
    def __init__(self, port):
        for _ in range(100):
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=60)
                break
            except OSError:
                time.sleep(0.2)
        else:
            raise SystemExit("Marionette did not start")
        self.buf = b""
        self.id = 0
        self._read()                                   # server hello

    def _read(self):
        while b":" not in self.buf:
            self.buf += self.s.recv(65536)
        n, rest = self.buf.split(b":", 1)
        n = int(n)
        while len(rest) < n:
            rest += self.s.recv(1 << 20)
        self.buf = rest[n:]
        return json.loads(rest[:n])

    def __call__(self, cmd, params=None):
        self.id += 1
        msg = json.dumps([0, self.id, cmd, params or {}]).encode()
        self.s.sendall(str(len(msg)).encode() + b":" + msg)
        _, _, err, res = self._read()
        if err:
            raise SystemExit(f"{cmd}: {err}")
        return res


def main(src, out, w=692, h=416):
    src, out, w, h = Path(src).resolve(), Path(out), int(w), int(h)
    m = re.search(r"@page\s*{\s*size:\s*([\d.]+)mm\s+([\d.]+)mm", src.read_text())
    pw, ph = (float(m.group(1)) / 10, float(m.group(2)) / 10) if m else (18.3, 11.0)
    prof = Path(tempfile.mkdtemp(prefix="ffrender_"))
    port = 2828 + (hash(str(prof)) % 1000)
    (prof / "user.js").write_text(
        f'user_pref("marionette.port", {port});\n'
        'user_pref("layout.css.devPixelsPerPx", "3.0");\n'
        'user_pref("browser.shell.checkDefaultBrowser", false);\n')
    ff = subprocess.Popen(["firefox", "--headless", "--marionette", "--no-remote",
                           "--profile", str(prof)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        mn = Marionette(port)
        mn("WebDriver:NewSession", {"capabilities": {}})
        mn("WebDriver:SetWindowRect", {"width": w, "height": h + 200})
        mn("WebDriver:Navigate", {"url": src.as_uri()})
        time.sleep(3)                                  # like Chrome's --virtual-time-budget=3000
        pdf = mn("WebDriver:Print", {"page": {"width": pw, "height": ph},
                                     "margin": {"top": 0, "bottom": 0, "left": 0, "right": 0},
                                     "background": True, "shrinkToFit": False,
                                     "orientation": "portrait"})["value"]
        out.with_suffix(".pdf").write_bytes(base64.b64decode(pdf))
        el = mn("WebDriver:FindElement", {"using": "css selector", "value": "svg"})["value"]
        png = mn("WebDriver:TakeScreenshot", {"id": list(el.values())[0], "full": False,
                                             "hash": False, "scroll": False})["value"]
        out.with_suffix(".png").write_bytes(base64.b64decode(png))
        mn("Marionette:Quit")
    finally:
        try:
            ff.wait(timeout=20)
        except subprocess.TimeoutExpired:
            ff.kill()
        shutil.rmtree(prof, ignore_errors=True)
    print(f"wrote {out}.pdf {out}.png ({pw * 10:.0f} x {ph * 10:.0f} mm)")


if __name__ == "__main__":
    main(*sys.argv[1:5])
