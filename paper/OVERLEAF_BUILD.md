# Building the Paper on Overleaf

No LaTeX compiler is installed on the project laptop, so `main.tex` has been checked only statically by `scripts/gate_6.py`. **The first Overleaf build is the first real compile.**

1. **Upload.** Zip the *contents* of `paper/` (`main.tex`, `references.bib`, `generated/`, `figures/`), so that `main.tex` is at the top level of the zip. In Overleaf choose *New Project → Upload Project*.
2. **Configure.** In *Menu*, set **Compiler: `pdfLaTeX`**, **TeX Live version: 2022 or newer**, and **Main document: `main.tex`**. `IEEEtran` and all other packages are part of Overleaf's TeX Live.
3. **Compile and check.** Click *Recompile*. Overleaf runs BibTeX by itself. In *Logs and output files* there should be no errors and no undefined references or citations. Then download the PDF as `main.pdf`.

To create the zip from the repository root (`logs/` is ignored by Git):

```powershell
.\.venv\Scripts\python.exe -m zipfile -c logs\paper_overleaf.zip paper\main.tex paper\references.bib paper\generated paper\figures
```

Do not use `Compress-Archive` from Windows PowerShell 5.1 here. It can store Windows path separators, which Linux systems may not read as folders.

## What to look at in the first PDF

- Wide tables and figures sit at the top of pages, sometimes a page after their first mention.
- Long file names in Annexure A can give small overfull boxes. These are cosmetic.
- Annexures should be titled "Annexure A" to "Annexure C".

## Do not edit on Overleaf

`generated/` and `references.bib` are copies of verified files. Change the source in the repository, regenerate, rerun the gate, and upload again. Text edits to `main.tex` made on Overleaf must be copied back and checked with `scripts/gate_6.py`.

If a compiler is installed later, the gate compiles the paper by itself and records the page count in `results/phase6_summary.json`.
