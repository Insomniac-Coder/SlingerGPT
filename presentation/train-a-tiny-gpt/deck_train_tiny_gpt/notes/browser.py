"""Find Chrome or Edge for the headless screenshots and the PDF, wherever Windows installed it.
    python -P notes/browser.py      prints its path (shoot.sh uses this); BROWSER=<path> picks one by hand."""
import os, shutil, sys
from pathlib import Path


def find_browser():
    if os.environ.get("BROWSER") and Path(os.environ["BROWSER"]).exists():
        return os.environ["BROWSER"]
    for name in ("chrome", "msedge", "google-chrome", "chromium"):
        if shutil.which(name):
            return shutil.which(name)
    # the usual install folders, from Windows' own settings (not a fixed drive)
    roots = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
    for root in filter(None, roots):
        for rel in (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe"):
            if (Path(root) / rel).exists():
                return str(Path(root) / rel)
    sys.exit("Chrome or Edge not found: set BROWSER to the path of chrome.exe or msedge.exe")


if __name__ == "__main__":
    print(find_browser())
