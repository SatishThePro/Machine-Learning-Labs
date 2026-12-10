# Adult data card

Source: UCI Adult census income dataset, Becker and Kohavi (1996), OpenML adult version 2. https://archive.ics.uci.edu/dataset/2/adult

License: CC BY 4.0 (UCI repository).

Size: 48842 rows, 14 features, one target. Training after deduplication: 34166; test: 14653.

Known biases: historical US census sampling, class imbalance and demographic income inequalities. Race and sex are sensitive features and may produce disparate outcomes. The historical threshold is not necessarily relevant today.

Privacy: no direct names, but combinations of demographic attributes may create re-identification risks. Educational use only; not suitable for consequential decisions without further assessment.

Quality: missing values, duplicates, conflicting labels and range violations are documented in results. Preprocessing is fitted on training only.

SHA256: e9caed4fbf58afd343cc93920e2eea184064bfc92497f582d43a519ccce5133c

## Dataset acquisition note
The OpenML API returned a JSONDecodeError. Therefore, the original Adult dataset was downloaded directly from the official UCI repository. The expected dimensions of 48,842 rows and 15 columns were verified.

## Dataset attribution
Becker, B. & Kohavi, R. (1996). Adult [Dataset].
UCI Machine Learning Repository.
https://doi.org/10.24432/C5XW20

License: https://creativecommons.org/licenses/by/4.0/

The dataset was reformatted and preprocessed for this laboratory assignment.
