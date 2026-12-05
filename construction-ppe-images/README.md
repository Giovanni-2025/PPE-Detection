See the main project documentation at [`../README.md`](../README.md) and evaluation tables at [`outputs/results_table.md`](outputs/results_table.md).

Quick start from this folder:

```powershell
.\run_all.ps1 -SkipTuning   # re-run overlays, crops, features, training, evaluation, inference
..\.venv\Scripts\python.exe scripts\08_infer.py --input path\to\image.jpg
```
