import numpy as np
from scipy import sparse


def top_reasons(model, matrix, reason_names, top_k=3):
    if len(matrix) == 0:
        return []
    names = tuple(dict.fromkeys(reason_names))
    slots = {name: i for i, name in enumerate(names)}
    groups = np.zeros((len(reason_names), len(names)))
    groups[np.arange(len(reason_names)), [slots[name] for name in reason_names]] = 1.0
    values = model.booster_.predict(matrix, pred_contrib=True, num_threads=2)
    if sparse.issparse(values):
        values = values.toarray()
    grouped = values[:, :-1] @ groups
    indices = np.argsort(-np.abs(grouped), axis=1, kind="stable")[:, :top_k]
    return [
        [
            {
                "feature": names[i],
                "direction": "increases_risk" if row[i] > 0 else "decreases_risk" if row[i] < 0 else "neutral",
                "contribution": float(row[i]),
            }
            for i in selected
        ]
        for row, selected in zip(grouped, indices)
    ]
