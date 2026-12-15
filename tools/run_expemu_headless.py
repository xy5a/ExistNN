import os
import sys

expemu_dir = os.environ.get("EXPEMU_DIR", "")
if "--expemu" in sys.argv:
    idx = sys.argv.index("--expemu")
    expemu_dir = sys.argv[idx + 1]
    del sys.argv[idx:idx + 2]
if not expemu_dir or not os.path.isdir(expemu_dir):
    print(
        "Error: EXPEmulator path not configured.\n"
        "Set EXPEMU_DIR=/path/to/EXPEmulator/expemu or pass --expemu /path/to/EXPEmulator/expemu.",
        file=sys.stderr,
    )
    sys.exit(2)
sys.path.insert(0, os.path.abspath(expemu_dir))
from core import expemu

class HeadlessUI(expemu.UIInterface):
    def __init__(self):
        self.exited = False
    def fill_rect(self, x, y, w, h, c): pass
    def draw_text(self, text, x, y, bg, fg): pass
    def get_pixel(self, x, y) -> int: return 0
    def is_key_down(self, key_id) -> bool: return False
    def query_key_event(self): return None
    def app_quit(self):
        self.exited = True
        raise SystemExit(0)

if __name__ == "__main__":
    exp_path = sys.argv[1]
    rootfs_path = sys.argv[2]
    ui = HeadlessUI()
    emu = expemu.Emulator(ui, rootfs_path, exp_path, -1)
    try:
        emu.emu_thread()
    except SystemExit:
        pass
    if not ui.exited:
        sys.exit(1)
