"""Build the anonymous manuscript and its standalone Method section."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        sys.stderr.write(result.stdout.decode("utf-8", errors="replace")[-4500:])
        raise SystemExit(result.returncode)


def compile_pdf(directory, stem, output, miktex):
    entry = f"{stem}.tex"
    if miktex:
        # Some per-user MiKTeX maps lag the installed Type 1 fonts.
        maps = r"\pdfmapfile{+libertine.map}\pdfmapfile{+newtx.map}\pdfmapfile{+zi4.map}"
        entry = maps + r"\input{" + entry + "}"
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={stem}", entry]
    run(command, directory)
    run(["bibtex", stem], directory)
    run(command, directory)
    run(command, directory)
    log = (directory / f"{stem}.log").read_text(errors="replace", encoding="utf-8")
    if "undefined citations" in log or "undefined references" in log:
        warnings = [line for line in log.splitlines() if "Warning" in line and "undefined" in line]
        raise ValueError(f"Unresolved cross-references in {stem}: {warnings}")
    shutil.copyfile(directory / f"{stem}.pdf", ROOT / output)
    for line in log.splitlines():
        if "Overfull" in line or "Missing character" in line:
            print(f"{stem}: {line}")
    print(f"Built {output}")


def main():
    run([sys.executable, str(ROOT / "tables.py")], ROOT)
    version = subprocess.check_output(["pdflatex", "--version"]).decode(errors="replace")
    with tempfile.TemporaryDirectory() as name:
        dest = Path(name)
        for file in ("main.tex", "method-only.tex", "method.tex", "method_flow.pdf",
                     "references.bib", "retrieval_rows.tex"):
            shutil.copy2(ROOT / file, dest)
        miktex = "MiKTeX" in version
        compile_pdf(dest, "main", "manuscript.pdf", miktex)
        compile_pdf(dest, "method-only", "method.pdf", miktex)


if __name__ == "__main__":
    main()
