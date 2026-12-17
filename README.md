# CKKS logistic regression inference: experiment scripts

Install with `pip install -r requirements.txt` (Python 3.12), then run from this folder.

| Script | Produces |
|---|---|
| cv.py | Table 3 and the nested cross-validation figures |
| acc.py | Table 4 and the validation accuracies |
| bench_main.py | Tables 5, 6, 7 and the CKKS error figures |
| bench_scaling.py | Table 8 |
| bench_layouts.py | Additional layout comparison on the test set (not tabulated) |
| attack.py | Model-extraction test (Section 5.7) |

he.py holds the data split, models and CKKS client/server code. Timings depend on the machine.
