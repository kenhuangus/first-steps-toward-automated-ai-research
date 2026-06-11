# Run statistics

10 runs, step 682/682.

| Run | val_loss | train_time |
|---|---|---|
| 0ba85a38 | 3.2792 | 185305ms |
| 480a14fb | 3.2776 | 185356ms |
| 6d5026b2 | 3.2757 | 185240ms |
| 8564f53a | 3.2781 | 185287ms |
| 86061a76 | 3.2776 | 185272ms |
| 8cddb50c | 3.2781 | 185472ms |
| a44577b7 | 3.2783 | 185461ms |
| b2d6620b | 3.2764 | 185387ms |
| bbeaed69 | 3.2787 | 186152ms |
| dcfcce13 | 3.2778 | 185313ms |

## Summary

|  | mean | std | min | max |
|---|---|---|---|---|
| val_loss | 3.27775 | 0.00103 | 3.2757 | 3.2792 |
| train_time (ms) | 185424.5 | 267.1 | 185240 | 186152 |

p(val_loss < 3.28) = **3.6e-05**

One-sided one-sample t-test, n = 10: `scipy.stats.ttest_1samp(accs, 3.28, alternative="less").pvalue`.
Reproduced scipy-free by `from_unoptimized/analyze_sweep.py` (regularized-incomplete-beta
t-distribution), which prints `n=10 val_loss=3.2778±0.0010 t=-6.880 p(mean<3.28)=3.612e-05 time=185.42±0.27s`.
