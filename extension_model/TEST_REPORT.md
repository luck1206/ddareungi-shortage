# E source branch verification

Source: original ddareungi_E_D_web_VSCode.zip. Git blob IDs verified against the archive:
- train_extension.py: ed78c12ae69febdbd7e1afb536fff7ba571fd434
- predict_extension.py: ab782f75c41b48fc13e03de5f01e5c3e20ccea8b
- test_extension.py: 2acb3c5098faa0c53b9313f4aaa10f010d80de04

Ran the original test_extension.py with the standalone nextday.py helper and the existing actual extension_run/ and inputs/ from the web ZIP. Exit code 0; stdout:

```text
Actual 2025 E replay: 2685 stations; 22 top50 true positives; SHAP additivity passed
Actual E weather checked against original KMA CSV
Fixed stats asof and same weekday/month lookup verified; 25 districts, 2763 stations
SYNTHETIC-only future weather: 2763 predictions, 15 features, no actual label, SHAP additivity verified
Wrong issuance rejected, missing-grid stations excluded, before-cutoff/far-future rejected
Future operation/label perturbation does not affect frozen stats
```

The Python environment emitted unrelated startup/runtime warmup and matplotlib cache warnings; the test process completed successfully. No retraining or real authenticated KMA call was performed in this verification. Future weather fixture results are not actual predictions. Model artifacts and source data remain separate from Git.
