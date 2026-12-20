def compute_macro_f1(df_true, preds):
    verticals = ["Goods", "Transport", "Realty", "Services"]
    scores = {}

    for v in verticals:
        mask = (df_true["vertical"] == v).values
        y_true = df_true.loc[mask, "target"].astype(str).values
        y_pred = [str(p) for p, m in zip(preds, mask) if m]

        T = sum(t != "NONE" for t in y_true)
        P = sum(p != "NONE" for p in y_pred)
        C = sum((t != "NONE") and (p == t) for t, p in zip(y_true, y_pred))

        f1 = (2 * C) / (P + T) if (P + T) > 0 else 0.0
        scores[v] = f1

    macro_f1 = sum(scores.values()) / len(verticals)
    return macro_f1, scores