"""Open the generated project in Power BI Desktop, when this computer has it."""
from __future__ import annotations

import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from . import export

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "powerbi"


def find() -> str | None:
    """The program Windows uses for .pbip files, or None (always None on a web server)."""
    if sys.platform != "win32":
        return None
    import winreg

    try:
        command = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, r"PowerBI.Project\shell\open\command")
    except OSError:
        return None
    program = shlex.split(command, posix=False)[0].strip('"')
    return program if Path(program).is_file() else None


def open_project(frame, name: str, program: str, folder: Path | None = None, start=subprocess.Popen) -> Path:
    """Write a new project folder (earlier ones are never overwritten) and open it."""
    folder = (folder or OUTPUT) / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    for relative, text in export.power_bi_files(frame, name).items():
        path = folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    project = next(folder.glob("*.pbip"))
    start([program, str(project)])
    return project
