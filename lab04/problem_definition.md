# Problem definition

The goal is to predict whether annual income exceeds $50,000 using the Adult census dataset. The 14 inputs describe age, employment, census weight, education, marital status, occupation, relationship, race, sex, capital gains and losses, weekly working hours and native country. The output is a binary income class: above $50,000 or at most $50,000.

Accuracy measures overall correctness, while F1 balances precision and recall for the positive class. Both metrics are important because the income categories are imbalanced. A logistic regression baseline is compared with a model using two additional derived features, capital net and hours per age.

The main constraints are reproducibility and prevention of preprocessing leakage. Raw data is preserved, schema and range violations are recorded, and a stratified split is made before cleaning. Imputation, clipping, scaling and categorical encoding are fitted using training data exclusively. Only training duplicates are removed; all test rows remain available for evaluation. A fixed seed, saved preprocessing components, configuration and SHA256 fingerprint document the experiment. Historical demographic biases and privacy risks limit the suitability of the dataset for real decisions.
