# Data card — Fashion-MNIST

Source: Zalando Research, https://github.com/zalandoresearch/fashion-mnist (MIT license). 70,000 labeled 28×28 grayscale images in ten clothing categories, official 60,000/10,000 split; 55,000/5,000 training/validation partition with seed 42. Inputs are scaled by 255 then normalized by mean 0.2860 and standard deviation 0.3530, matching Lab 03. No fitted transformations use test data.

The pipeline checks pixel format/range, labels, missing/nonfinite values, class counts and split-index disjointness. It does not claim to verify subjective label correctness or deduplicate identical images across splits. Processed data and split indices are reproducible; hash and counts are recorded in results/data_validation.json. Raw data stays in the root data directory.

Limitations: curated grayscale product images do not represent real retail photos, lighting, backgrounds, people or all clothing styles. No personal identifiers are expected; do not extend to identifying customers.
