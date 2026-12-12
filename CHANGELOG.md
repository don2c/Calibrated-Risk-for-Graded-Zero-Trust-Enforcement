# Artifact changes

## 2026-12-12

- Added one-command result replay, machine-readable exports for all five manuscript tables, plot-data exports, structural validation, reference checksums, and continuous integration.
- Added true labels and predicted labels to newly generated prediction archives.
- Added explicit test-index alignment checks before paired McNemar tests.
- Recorded bounded differences between a subset of legacy compact labels and the full-precision run metrics. The largest aggregate difference is 0.00325, caused by deriving old compact labels after probability compression. New training outputs store full-precision arg-max labels directly.
- Corrected the cross-day random-forest class mapping. Portmap is absent from the 12 January training day. Scikit-learn therefore returns seven probability columns with class labels `0,1,2,3,5,6,7`. The earlier evaluation treated the columns as labels `0..6`, shifting Syn, UDP, and UDPLag predictions. The corrected known-class macro-F1 is 69.12%, replacing 52.42%. Binary detection statistics are unchanged.
- Added a context-window audit that checks causal indices, destination consistency, and held-out covariate edges into earlier split stages when processed arrays are available.
