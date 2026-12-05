# Results on the testing split (202 images)

## Model comparison (detection @ IoU>=0.5 + crop classification)

| cls | model | det_P | det_R | det_F1 | AP50 | crop_f1 | crop_auc |
|---|---|---|---|---|---|---|---|
| helmet | Random Forest | 0.694 | 0.456 | 0.551 | 0.479 | 0.856 | 0.987 |
| helmet | XGBoost | 0.831 | 0.497 | 0.622 | 0.523 | 0.946 | 0.996 |
| helmet | KNN | 0.536 | 0.480 | 0.506 | 0.462 | 0.881 | 0.975 |
| helmet | ANN (MLP) | 0.572 | 0.517 | 0.543 | 0.484 | 0.937 | 0.993 |
| vest | Random Forest | 0.764 | 0.652 | 0.703 | 0.683 | 0.883 | 0.990 |
| vest | XGBoost | 0.863 | 0.681 | 0.761 | 0.736 | 0.943 | 0.996 |
| vest | KNN | 0.627 | 0.678 | 0.652 | 0.671 | 0.871 | 0.982 |
| vest | ANN (MLP) | 0.749 | 0.699 | 0.723 | 0.712 | 0.919 | 0.991 |

## Detection-level metrics (threshold tuned on validation subset)

| cls | model | threshold | gt | TP | FP | FN | precision | recall | f1 | AP50 | candidate_recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| helmet | Random Forest | 0.525 | 298 | 136 | 60 | 162 | 0.694 | 0.456 | 0.551 | 0.479 | 0.570 |
| helmet | XGBoost | 0.900 | 298 | 148 | 30 | 150 | 0.831 | 0.497 | 0.622 | 0.523 | 0.570 |
| helmet | KNN | 0.725 | 298 | 143 | 124 | 155 | 0.536 | 0.480 | 0.506 | 0.462 | 0.570 |
| helmet | ANN (MLP) | 0.875 | 298 | 154 | 115 | 144 | 0.572 | 0.517 | 0.543 | 0.484 | 0.570 |
| vest | Random Forest | 0.600 | 342 | 223 | 69 | 119 | 0.764 | 0.652 | 0.703 | 0.683 | 0.798 |
| vest | XGBoost | 0.950 | 342 | 233 | 37 | 109 | 0.863 | 0.681 | 0.761 | 0.736 | 0.798 |
| vest | KNN | 0.775 | 342 | 232 | 138 | 110 | 0.627 | 0.678 | 0.652 | 0.671 | 0.798 |
| vest | ANN (MLP) | 0.925 | 342 | 239 | 80 | 103 | 0.749 | 0.699 | 0.723 | 0.712 | 0.798 |

## Crop-level classification metrics (p >= 0.5)

| cls | model | n | pos | neg | precision | recall | f1 | roc_auc | AP |
|---|---|---|---|---|---|---|---|---|---|
| helmet | Random Forest | 2040 | 510 | 1530 | 0.985 | 0.757 | 0.856 | 0.987 | 0.970 |
| helmet | XGBoost | 2040 | 510 | 1530 | 0.985 | 0.910 | 0.946 | 0.996 | 0.990 |
| helmet | KNN | 2040 | 510 | 1530 | 0.900 | 0.863 | 0.881 | 0.975 | 0.956 |
| helmet | ANN (MLP) | 2040 | 510 | 1530 | 0.971 | 0.906 | 0.937 | 0.993 | 0.983 |
| vest | Random Forest | 3680 | 920 | 2760 | 0.958 | 0.818 | 0.883 | 0.990 | 0.972 |
| vest | XGBoost | 3680 | 920 | 2760 | 0.955 | 0.932 | 0.943 | 0.996 | 0.989 |
| vest | KNN | 3680 | 920 | 2760 | 0.817 | 0.933 | 0.871 | 0.982 | 0.957 |
| vest | ANN (MLP) | 3680 | 920 | 2760 | 0.942 | 0.898 | 0.919 | 0.991 | 0.978 |

## Detection recall by GT box size

| cls | model | large >=96px | medium 32-96px | small <32px |
|---|---|---|---|---|
| helmet | ANN (MLP) | 0.764 | 0.288 | 0.264 |
| helmet | KNN | 0.730 | 0.288 | 0.198 |
| helmet | Random Forest | 0.716 | 0.237 | 0.176 |
| helmet | XGBoost | 0.757 | 0.254 | 0.231 |
| vest | ANN (MLP) | 0.809 | 0.647 | 0.111 |
| vest | KNN | 0.804 | 0.595 | 0.111 |
| vest | Random Forest | 0.804 | 0.534 | 0.037 |
| vest | XGBoost | 0.809 | 0.603 | 0.074 |

## Best hyper-parameters (5-fold GroupKFold CV on training split)

| cls | model | params | cv_AP | val_F1 | threshold |
|---|---|---|---|---|---|
| helmet | Random Forest | {"max_depth": null, "min_samples_leaf": 1} | 0.976 | 0.607 | 0.525 |
| helmet | XGBoost | {"learning_rate": 0.1, "max_depth": 4} | 0.989 | 0.652 | 0.900 |
| helmet | KNN | {"n_neighbors": 31, "weights": "distance"} | 0.964 | 0.570 | 0.725 |
| helmet | ANN (MLP) | {"alpha": 0.01, "hidden_layer_sizes": [128]} | 0.981 | 0.596 | 0.875 |
| vest | Random Forest | {"max_depth": null, "min_samples_leaf": 1} | 0.971 | 0.617 | 0.600 |
| vest | XGBoost | {"learning_rate": 0.05, "max_depth": 6} | 0.990 | 0.685 | 0.950 |
| vest | KNN | {"n_neighbors": 31, "weights": "distance"} | 0.962 | 0.629 | 0.775 |
| vest | ANN (MLP) | {"alpha": 0.0001, "hidden_layer_sizes": [128]} | 0.982 | 0.667 | 0.925 |
