"""Build from an installed, locked Windows Python 3.12 environment."""
import os
import subprocess
import sys
import zipfile
from importlib.metadata import distribution
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.chdir(root)
out = Path("dist")
out.mkdir(exist_ok=True)
base = Path(sys.base_prefix)
site = (Path(sys.prefix) / "Lib/site-packages").resolve()
if sys.version_info[:2] != (3, 12) or not site.is_dir():
    raise RuntimeError("Run with the project's Python 3.12 virtual environment")
runtime = out / "runtime.zip"
if "--reuse" not in sys.argv:
    with zipfile.ZipFile(runtime, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for file in base.iterdir():
            if file.name in {"python.exe", "pythonw.exe", "LICENSE.txt"} or file.suffix == ".dll":
                z.write(file, file.name)
        for folder in ("DLLs", "Lib", "tcl"):
            for file in (base / folder).rglob("*"):
                rel = file.relative_to(base)
                if file.is_file() and not {"__pycache__", "site-packages"}.intersection(rel.parts):
                    z.write(file, rel)
        seen = set()
        for pin in Path("requirements.lock").read_text().splitlines():
            name, version = pin.split("==")
            dist = distribution(name)
            assert dist.version == version, name
            for item in dist.files or ():
                if ".." in item.parts or item.suffix == ".pyc" or item.name in {"direct_url.json", ".env"}:
                    continue
                file = Path(dist.locate_file(item)).resolve()
                if file.is_relative_to(site) and file.is_file() and file not in seen:
                    z.write(file, Path("Lib/site-packages") / file.relative_to(site))
                    seen.add(file)
with zipfile.ZipFile(out / "app.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in ("main.py", "config.py", "README.md", ".env.example", "requirements.lock"):
        z.write(name)
    for folder in ("actions", "brain", "screen", "memory", "ui", "voice"):
        for file in Path(folder).glob("*.py"):
            z.write(file)
compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:x64",
                "/reference:System.IO.Compression.dll", "/reference:System.IO.Compression.FileSystem.dll",
                "/resource:dist\\runtime.zip,runtime", "/resource:dist\\app.zip,app",
                "/out:dist\\ThinkSetup.exe", "packaging_win\\Setup.cs"], check=True)
