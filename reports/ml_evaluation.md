# FootMind AI — ML Evaluation

## Selected model

Gradient Boosting

## Dataset

- Training shots: 1180
- Testing shots: 320
- Training matches: 293
- Testing matches: 74
- Shared matches: 0

## Cross-validation

- Best CV RMSE: 0.087551
- Baseline CV RMSE: 0.154307
- Beats baseline: True

## Final test metrics

{'MAE': 0.053099230909440166, 'RMSE': 0.08910288147151481, 'R2': 0.7208475481926317, 'Outside_bounds': 1}

## Limitations

- The model approximates Understat xG.
- It is not a calibrated goal probability model.
- The dataset covers one season only.
- Rare shot categories may be less reliable.
- Ambiguous last actions are mapped to Unknown.
- Permutation importance is not causal.
- Raw predictions are used for evaluation.
- UI predictions are clipped to [0, 1].
