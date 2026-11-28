"""Open the demo in headless Firefox, report JS errors and screenshot each section (no install needed).
    python3 demo/tools/check_page.py demo/index.html demo/_shots ["JS to run first"]"""
import base64, shutil, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Paper_5_MIA" / "tools"))
from render_d3_firefox import Marionette
html, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
pre = sys.argv[3] if len(sys.argv) > 3 else ""
prof = Path(tempfile.mkdtemp(prefix="ffshot_")); port = 4900 + (hash(str(prof)) % 900)
(prof / "user.js").write_text(f'user_pref("marionette.port", {port});\nuser_pref("layout.css.devPixelsPerPx", "1.5");\n')
ff = subprocess.Popen(["firefox", "--headless", "--marionette", "--no-remote", "--profile", str(prof)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    mn = Marionette(port); mn("WebDriver:NewSession", {"capabilities": {}})
    mn("WebDriver:SetWindowRect", {"width": 1180, "height": 1000})
    mn("WebDriver:Navigate", {"url": html.as_uri()}); time.sleep(2)
    if pre:
        mn("WebDriver:ExecuteScript", {"script": pre, "args": []}); time.sleep(1.2)
    print("errors:", mn("WebDriver:ExecuteScript", {"script": "return window.__errs", "args": []})["value"])
    for sid in ["s-how", "s-audit", "s-mech", "s-fid", "s-turing"]:
        el = mn("WebDriver:FindElement", {"using": "css selector", "value": f"#{sid}"})["value"]
        png = mn("WebDriver:TakeScreenshot", {"id": list(el.values())[0], "full": False, "hash": False, "scroll": True})["value"]
        (out / f"{sid}.png").write_bytes(base64.b64decode(png))
    mn("Marionette:Quit")
finally:
    try: ff.wait(timeout=20)
    except subprocess.TimeoutExpired: ff.kill()
    shutil.rmtree(prof, ignore_errors=True)
print("shots in", out)
