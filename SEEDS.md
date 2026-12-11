# Seeds used for the current report numbers

| Step | Seed / setting |
|---|---|
| Hard-task / control holdout `train_test_split` | `random_state=42`, `test_size=0.30`, `stratify=y` |
| Stratified 5-fold CV | `StratifiedKFold(5, shuffle=True, random_state=42)` |
| Decision-tree `ccp_alpha` inner search | same outer seed; inner folds use sklearn defaults with `random_state=42` on the tree |
| DecisionTreeClassifier | `random_state=42` |
| Random forest (hard task) | `random_state=42`, `n_estimators=300`, `min_samples_leaf=2`, `max_features="sqrt"` |
| ExoMiner adapted training | seed 42 (see `exominer_adapted/training_run/config.json`) |
| ExoMiner event folds | star-grouped folds stored in `prepared_inputs/folds/` |
| 22-scalar random forest | `random_state=42`, `n_estimators=300`, `min_samples_leaf=2`, `max_features="sqrt"`, `class_weight="balanced_subsample"` |
| Paired star bootstrap (RF vs ExoMiner AP) | `np.random.default_rng(42)`, 2000 resamples |

All current protocol numbers use seed **42**. Do not mix with the archived 80/20 split.
