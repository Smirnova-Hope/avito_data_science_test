import json
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from metrics import compute_macro_f1
from candidates import extract_candidates, parse_price_value, UNIT_MAG, UNIT_CUR
import csv

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

POS_LEFT_RE = re.compile(
    r"(за|до|максимум|бюджет|отдадите|заберу|готов|дам|предлагаю|рассмотрю|куплю|край|около|районе|налич|на руках|цен[аеу])\s*$",
    re.IGNORECASE,
)
NEG_LEFT_RE = re.compile(
    r"(скидк|скинет|скинуть|скинь|уступит|доплат|доставк|пробег|год|этаж|комнат|размер|объем|вес|возраст|диаметр|высота|ширина|длина|площадь|метрах|числа|в|с|от|через|после|до\s+\d+:)\s*$",
    re.IGNORECASE,
)
NEG_RIGHT_RE = re.compile(
    r"^\s*(скид|доплат|достав|пробег|км|год|г\.|г\b|лет|мес|дн|час|мин|сек|этаж|кв|м2|м²|метр|см|мм|кг|гр|л\b|л\.с|лс|шт|штук|пар|раз|чел|комн|сот|га\b|%|проц|январ|феврал|март|апрел|мая|май|июн|июл|август|сентябр|октябр|ноябр|декабр|числ|:)",
    re.IGNORECASE,
)
POS_RIGHT_RE = re.compile(
    r"^\s*(\?|отдадите|отдашь|заберу|забрал|готов|куплю|рассмотрю|предлагаю|устроит|норм|максимум|край|налич|сразу|сегодня|могу)",
    re.IGNORECASE,
)


def build_candidate_rows(df, is_train=True):
    rows = []
    for chat_idx, row in df.iterrows():
        msgs = json.loads(row["payload"])
        v = row["vertical"]
        target = str(row["target"]) if is_train else None

        total_msgs = len(msgs)
        buyer_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is False]
        seller_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is True]

        seller_vals = []
        seller_spans = set()
        for _, stext in seller_msgs:
            for sp, _, _ in extract_candidates(stext):
                seller_spans.add(sp)
                seller_vals.append(parse_price_value(sp))
        seller_max = max(seller_vals) if seller_vals else 0.0

        chat_cands = []
        for b_order, (m_idx, text) in enumerate(buyer_msgs):
            cands = extract_candidates(text)
            for span, start, end in cands:
                val = parse_price_value(span)
                chat_cands.append((m_idx, b_order, text, span, start, end, val, len(cands)))

        if not chat_cands:
            continue

        vals = [c[6] for c in chat_cands]
        max_val = max(vals)
        min_val = min(vals)
        unique_spans = len(set(c[3] for c in chat_cands))

        for c_order, (m_idx, b_order, text, span, start, end, val, msg_cand_cnt) in enumerate(chat_cands):
            left_ctx = text[max(0, start - 50):start]
            right_ctx = text[end:min(len(text), end + 50)]
            masked_msg = text[:start] + " TARGETPRICE " + text[end:]

            prev_msg = str(msgs[m_idx - 1].get("text", "")) if m_idx > 0 else ""
            prev_side = "SELLER" if (m_idx > 0 and msgs[m_idx - 1]["side"]) else "BUYER"
            next_msg = str(msgs[m_idx + 1].get("text", "")) if m_idx + 1 < total_msgs else ""
            next_side = "SELLER" if (m_idx + 1 < total_msgs and msgs[m_idx + 1]["side"]) else "BUYER"

            is_digits = bool(re.fullmatch(r"\d+", span))
            has_space = (" " in span) or ("\xa0" in span)
            has_dot = "." in span
            has_comma = "," in span
            has_mag = bool(re.search(UNIT_MAG, span, re.IGNORECASE))
            has_cur = bool(re.search(UNIT_CUR, span, re.IGNORECASE))
            is_word_only = not bool(re.search(r"\d", span))
            is_year = is_digits and len(span) == 4 and (1970 <= val <= 2028)
            ends_00 = bool(re.search(r"00$", span))
            ends_000 = bool(re.search(r"000$", span))
            is_questionnaire = int("Задача составлена по" in text or "Вот подробности" in text)
            is_voice = int("<VOICE>" in text)

            ctx_text = (
                f"VERT_{v} {masked_msg} __LEFT__ {left_ctx[-30:]} __RIGHT__ {right_ctx[:30]} "
                f"__PREV_{prev_side}__ {prev_msg[:120]} __NEXT_{next_side}__ {next_msg[:120]}"
            )
            local_ctx = f"{left_ctx[-25:]} TARGETPRICE {right_ctx[:25]}"

            num_feats = [
                np.log1p(max(val, 0.0)),
                np.log1p(max(max_val, 0.0)),
                val / (max_val + 1e-5),
                int(val == max_val),
                int(val == min_val),
                len(chat_cands),
                unique_spans,
                msg_cand_cnt,
                c_order / max(len(chat_cands) - 1, 1),
                int(c_order == len(chat_cands) - 1),
                m_idx / max(total_msgs - 1, 1),
                b_order / max(len(buyer_msgs) - 1, 1),
                int(b_order == 0),
                int(b_order == len(buyer_msgs) - 1),
                total_msgs,
                len(buyer_msgs),
                len(seller_msgs),
                start / max(len(text), 1),
                end / max(len(text), 1),
                np.log1p(len(text)),
                int(is_digits),
                int(has_space),
                int(has_dot),
                int(has_comma),
                int(has_mag),
                int(has_cur),
                int(is_word_only),
                int(is_year),
                int(ends_00),
                int(ends_000),
                int(val < 10),
                int(10 <= val < 100),
                int(100 <= val < 1000),
                int(val >= 1000),
                int(is_questionnaire),
                int(is_voice),
                int(len(seller_vals) > 0),
                np.log1p(max(seller_max, 0.0)),
                val / (seller_max + 1e-5) if seller_max > 0 else 0.0,
                int(span in seller_spans),
                int(bool(POS_LEFT_RE.search(left_ctx))),
                int(bool(NEG_LEFT_RE.search(left_ctx))),
                int(bool(POS_RIGHT_RE.search(right_ctx))),
                int(bool(NEG_RIGHT_RE.search(right_ctx))),
                int("?" in right_ctx[:15]),
                int(v == "Goods"),
                int(v == "Transport"),
                int(v == "Realty"),
                int(v == "Services"),
            ]

            rows.append({
                "chat_idx": chat_idx,
                "vertical": v,
                "span": span,
                "ctx_text": ctx_text,
                "local_ctx": local_ctx,
                "num_feats": num_feats,
                "label": int(span == target) if is_train else 0,
            })
    return pd.DataFrame(rows)


def predict_with_thresholds(df, best_df, thresholds):
    preds = []
    for idx, row in df.iterrows():
        v = row["vertical"]
        if idx in best_df.index and best_df.loc[idx, "prob"] >= thresholds[v]:
            preds.append(best_df.loc[idx, "span"])
        else:
            preds.append("NONE")
    return preds


def tune_thresholds(df, best_df):
    best_th = {}
    for v in VERTICALS:
        best_f1, best_t = -1.0, 0.5
        sub_df = df[df["vertical"] == v]
        y_true = sub_df["target"].astype(str).values
        for t in np.linspace(0.20, 0.75, 56):
            preds_v = [
                best_df.loc[idx, "span"]
                if (idx in best_df.index and best_df.loc[idx, "prob"] >= t)
                else "NONE"
                for idx in sub_df.index
            ]
            T = sum(y != "NONE" for y in y_true)
            P = sum(p != "NONE" for p in preds_v)
            C = sum((y != "NONE") and (p == y) for y, p in zip(y_true, preds_v))
            f1 = (2 * C) / (P + T) if (P + T) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, t
        best_th[v] = round(float(best_t), 3)
    return best_th


train = pd.read_csv("data/train.csv", dtype={"chat_id": str})
val = pd.read_csv("data/val.csv", dtype={"chat_id": str})
test = pd.read_csv("data/test.csv", dtype={"chat_id": str})

tr_cands = build_candidate_rows(train, is_train=True)
va_cands = build_candidate_rows(val, is_train=False)
te_cands = build_candidate_rows(test, is_train=False)

vec_word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=35000, sublinear_tf=True)
vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=25000, sublinear_tf=True)
scaler = StandardScaler()

X_tr = hstack([
    vec_word.fit_transform(tr_cands["ctx_text"]),
    vec_char.fit_transform(tr_cands["local_ctx"]),
    csr_matrix(scaler.fit_transform(np.vstack(tr_cands["num_feats"].values))),
]).tocsr()

X_va = hstack([
    vec_word.transform(va_cands["ctx_text"]),
    vec_char.transform(va_cands["local_ctx"]),
    csr_matrix(scaler.transform(np.vstack(va_cands["num_feats"].values))),
]).tocsr()

X_te = hstack([
    vec_word.transform(te_cands["ctx_text"]),
    vec_char.transform(te_cands["local_ctx"]),
    csr_matrix(scaler.transform(np.vstack(te_cands["num_feats"].values))),
]).tocsr()

model = LogisticRegression(C=1.5, solver="lbfgs", tol=1e-3, max_iter=300)
model.fit(X_tr, tr_cands["label"].values)

va_cands["prob"] = model.predict_proba(X_va)[:, 1]
best_va = va_cands.loc[va_cands.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")

best_thresholds = tune_thresholds(val, best_va)
val_preds = predict_with_thresholds(val, best_va, best_thresholds)
m_opt, s_opt = compute_macro_f1(val, val_preds)
print(f"VAL Macro-F1: {m_opt:.4f}", s_opt)

te_cands["prob"] = model.predict_proba(X_te)[:, 1]
best_te = te_cands.loc[te_cands.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")
test_preds = predict_with_thresholds(test, best_te, best_thresholds)

submission = pd.DataFrame({
    "chat_id": test["chat_id"],
    "target_price": test_preds,
})
submission.to_csv("answer.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

check = pd.read_csv("answer.csv", dtype=str, keep_default_na=False)
assert list(check.columns) == ["chat_id", "target_price"]
assert len(check) == len(test)
assert check["chat_id"].nunique() == len(test)
assert set(check["chat_id"]) == set(test["chat_id"])
assert (check["target_price"].str.strip() == "").sum() == 0

print("Файл answer.csv готов! Строк:", len(check))