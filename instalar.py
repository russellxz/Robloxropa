"""Instala Robloxropa en Windows:  python instalar.py
Crea el entorno fuera de OneDrive, descarga las plantillas oficiales, registra el MCP en Claude Code y Codex/ChatGPT y pone un acceso directo."""
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
CASA = Path.home() / ".robloxropa"
PY = CASA / "venv" / "Scripts" / "python.exe"
MCP = RAIZ / "iniciar_mcp.py"
BASE = "https://prod.docsiteassets.roblox.com/assets/"
MANIQUI = BASE + "art/reference-files/ClassicMannequin_With-Cages.fbx"
JAULAS = BASE + "modeling/meshes/reference-files/Clothing_Cage_Templates.zip"


def entorno():
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv.exe")
    con_uv = Path(uv).exists()
    if not PY.exists():
        CASA.mkdir(exist_ok=True)
        subprocess.run([uv, "venv", str(CASA / "venv")] if con_uv else [sys.executable, "-m", "venv", str(CASA / "venv")], check=True)
    req = str(RAIZ / "requirements.txt")
    subprocess.run([uv, "pip", "install", "--python", str(PY), "-r", req] if con_uv else [str(PY), "-m", "pip", "install", "-r", req], check=True)


def plantillas():
    P = RAIZ / "plantillas"
    m, z = P / "maniqui" / "ClassicMannequin_With-Cages.fbx", P / "zip" / "Clothing_Cage_Templates.zip"
    for url, f in ((MANIQUI, m), (JAULAS, z)):
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            print("Descargando", f.name)
            t = f.with_suffix(".parte")
            urllib.request.urlretrieve(url, t)
            t.rename(f)
    if not (P / "zip" / "x").exists():
        zipfile.ZipFile(z).extractall(P / "zip" / "x")


def registrar():
    c = shutil.which("claude") or str(Path.home() / ".local/bin/claude.exe")
    if Path(c).exists():
        ya = subprocess.run([c, "mcp", "get", "robloxropa"], capture_output=True).returncode == 0
        if not ya:
            subprocess.run([c, "mcp", "add", "--scope", "user", "robloxropa", "--", str(PY), str(MCP)], check=True)
        print("Claude Code: servidor MCP registrado")
    f = Path.home() / ".codex" / "config.toml"
    if f.exists():
        t = f.read_text(encoding="utf8")
        if not re.search(r"^\[mcp_servers\.robloxropa\]", t, re.M):
            shutil.copy2(f, f.with_name("config.toml.copia-robloxropa"))
            with f.open("a", encoding="utf8", newline="") as s:
                s.write(f"\n\n[mcp_servers.robloxropa]\ncommand = '{PY}'\nargs = ['{MCP}']\nstartup_timeout_sec = 60\ntool_timeout_sec = 300\n")
        print("Codex/ChatGPT: servidor MCP registrado")


def acceso_directo():
    subprocess.run([str(PY), "-c", "from ropa.icono import crear; crear()"], cwd=RAIZ, check=True)
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'Robloxropa.lnk'));"
          "$s.TargetPath=$env:RR_PY;$s.Arguments='-m ropa.ventana';$s.WorkingDirectory=$env:RR_DIR;$s.IconLocation=$env:RR_ICO;$s.Description='Ver la ropa mientras se modela';$s.Save()")
    e = dict(os.environ, RR_PY=str(PY.with_name("pythonw.exe")), RR_DIR=str(RAIZ), RR_ICO=str(CASA / "icono.ico"))
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=e, check=True)
    print("Acceso directo «Robloxropa» en el escritorio")


if __name__ == "__main__":
    entorno(), plantillas()
    print("Preparando el maniquí (1 minuto la primera vez)")
    subprocess.run([str(PY), "-c", "from ropa.cuerpo import cuerpo; cuerpo()"], cwd=RAIZ, check=True)
    registrar(), acceso_directo()
    print("Listo. Reinicia la sesión de Claude Code o ChatGPT para que aparezcan las herramientas.")
