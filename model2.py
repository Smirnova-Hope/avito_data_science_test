import csv
import json
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from metrics import compute_macro_f1

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

NUM_PATTERN = r"\d+(?:(?:[ \xa0'’]\d{3})+|[.,]\d{3}(?:[.,]\d{3})*|[.,]\d+)?"
NO_LETTER_AFTER = r"(?![а-яА-ЯёЁa-zA-Z])"
BEFORE_RUB_OR_END = rf"(?:(?=[ \xa0]*\.?[ \xa0]*(?:руб|р\b|₽))|{NO_LETTER_AFTER})"

UNIT_MAG = (
    r"(?:"
    rf"т\.?[ \xa0]*р\.?{NO_LETTER_AFTER}"
    rf"|тысяч[иуа]?{NO_LETTER_AFTER}"
    rf"|тыс(?:яч|ч|щ)?\.?{BEFORE_RUB_OR_END}"
    rf"|тыщ\.?{BEFORE_RUB_OR_END}"
    rf"|миллион(?:ов|а|ы)?{NO_LETTER_AFTER}"
    rf"|мил(?:л|ь)?\.?{BEFORE_RUB_OR_END}"
    rf"|млн\.?{BEFORE_RUB_OR_END}"
    rf"|мл\.?{BEFORE_RUB_OR_END}"
    rf"|лям(?:ов|а|ы)?{NO_LETTER_AFTER}"
    rf"|кк{NO_LETTER_AFTER}"
    rf"|к{NO_LETTER_AFTER}"
    rf"|т\.?{BEFORE_RUB_OR_END}"
    rf"|м{NO_LETTER_AFTER}"
    r")"
)
UNIT_CUR = (
    r"(?:"
    rf"рублей{NO_LETTER_AFTER}"
    rf"|рубл(?:я|ь|ей)?{NO_LETTER_AFTER}"
    rf"|руб\.?{NO_LETTER_AFTER}"
    rf"|рэ{NO_LETTER_AFTER}"
    r"|₽|\$|€"
    rf"|р\.?{NO_LETTER_AFTER}"
    r")"
)
PRICE_RE = re.compile(
    rf"(?<!\d)({NUM_PATTERN}(?:[ \xa0]*{UNIT_MAG}(?:[ \xa0]+\d{{1,3}}(?:[ \xa0]*{UNIT_MAG})?)?(?:[ \xa0]*{UNIT_CUR})?|[ \xa0]*{UNIT_CUR})?)",
    re.IGNORECASE,
)
WORD_PRICE_RE = re.compile(
    r"(?<!\w)("
    r"(?:(?:один|одного|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|полтора|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|пятьдесят|сорок|тридцать|двадцать)\s+)?"
    r"(?:миллион(?:а|ов)?|мильон(?:а|ов)?|милион(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?|тысяч(?:а|у|и)?|сотку|сотка|полтинник|десятку|полмиллиона|полтора)"
    r"(?:\s+(?:\d{1,3}(?:[ \xa0]*(?:т\.?[ \xa0]*р\.?|тыс\.?|тысяч[иуа]?|р\.?|руб\.?|рублей|₽))?|тысяч(?:а|у|и)?|рублей|руб|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|пятьдесят|тридцать|двадцать))*"
    r")(?!\w)",
    re.IGNORECASE,
)

POS_LEFT_RE = re.compile(
    r"(за|до|максимум|макс|бюджет|отдадите|отдашь|заберу|забрал|готов|дам|предлагаю|предложу|рассмотрю|куплю|край|около|районе|райне|налич|на руках|цен[аеу]|вижу\s+в|не\s+более|ближе\s+к|могу|потяну|устроит|крайняя|давай|давайте|лимит|сумма|рассчитываю\s+на|ориентир|ставлю|предложение|хотелось\s+бы|не\s+ниже|не\s+дороже|итого|по)\s*$",
    re.IGNORECASE,
)
NEG_LEFT_RE = re.compile(
    r"(скидк|скинет|скинуть|скинь|уступит|доплат|доставк|пересыл|пробег|год|этаж|комнат|размер|объем|объём|вес|возраст|диаметр|высота|ширина|длина|площадь|метрах|числа|через|после|ваз|газ|уаз|бмв|тн\s*вэд|артикул|номер|тел|звоните|серия|модель|выпуск|кузов|дом|кв\.?|подъезд|офис|аванс|залог|предоплат|взнос|рассрочк|ипотек|кредит|комисси|налог|процент|id|vin|вин)\s*$",
    re.IGNORECASE,
)
NEG_RIGHT_RE = re.compile(
    r"^\s*(скид|доплат|достав|пересыл|пробег|тыс\.?\s*км|км|год|г\.|г\b|гв|г\.в|лет|мес|дн|дней|дня|час|мин|сек|этаж|кв|м2|м²|метр|см|мм|кг|гр|гб|тб|gb|tb|w\b|вт|л\b|л\.с|лс|шт|штук|пар|раз|чел|комн|сот|га\b|%|проц|январ|феврал|март|апрел|мая|май|июн|июл|август|сентябр|октябр|ноябр|декабр|числ|:|ч\b|с\b|до\s+\d+:)",
    re.IGNORECASE,
)
POS_RIGHT_RE = re.compile(
    r"^\s*(\?|отдадите|отдашь|заберу|забрал|готов|куплю|рассмотрю|предлагаю|устроит|норм|максимум|край|налич|сразу|сегодня|завтра|могу|возьму|бы|приобрел|по\s+рукам|забрали|уйдет|уйдёт|отдай|нормуль|устроило|пойдёт|пойдет|ок\b)",
    re.IGNORECASE,
)
REJECT_RE = re.compile(
    r"(не\s+готов|не\s+дам|не\s+потяну|не\s+могу|дорого|многоват|ошибся|ошиблась|передумал|не\s+устроит|не\s+вариант|дороже|меньше\s+не|ниже\s+не|не\s+подходит)",
    re.IGNORECASE,
)
DISCOUNT_CTX_RE = re.compile(
    r"(скидк|скинуть|скинете|скиньте|сброс|доплат|доставк|пересыл|аванс|залог|предоплат|комисси|налог|торговаться\s+на|уступить\s+на)",
    re.IGNORECASE,
)
BARGAIN_CTX_RE = re.compile(
    r"(торг|уступит|отдадит|отдашь|заберу|куплю|бюджет|максимум|край|готов|предлагаю|предлож|цену\s+вижу|на\s+руках|наличк|рассмотрю|дам\s+\d|хотелось\s+бы\s+(?:до|не)|сколько\s+уступит|последняя\s+цена)",
    re.IGNORECASE,
)


def extract_candidates(text):
    clean = re.sub(r"<[^>]+>", lambda m: " " * len(m.group(0)), text)
    candidates = []
    seen = set()
    for m in PRICE_RE.finditer(clean):
        span = m.group(1).strip()
        start, end = m.start(1), m.end(1)
        if span.endswith(".") and not re.search(r"т\.?\s*р\.$", span, re.IGNORECASE):
            sc = span.rstrip(".")
            if sc:
                end -= len(span) - len(sc)
                span = sc
        variants = [(span, start, end)]
        m_single = re.match(rf"^({NUM_PATTERN})[ \xa0]+([мткр]\.?)$", span, re.IGNORECASE)
        if m_single:
            base = m_single.group(1)
            variants.append((base, start, start + len(base)))
        m_comp = re.match(rf"^({NUM_PATTERN}[ \xa0]*(?:млн\.?|мл\.?|мил\.?|лям\w*|м))[ \xa0]+(\d{{1,3}})(.*)$", span, re.IGNORECASE)
        if m_comp:
            p1 = m_comp.group(1)
            variants.append((p1, start, start + len(p1)))
        for s_txt, st, en in variants:
            key = (st, en, s_txt)
            if key not in seen and s_txt:
                seen.add(key)
                candidates.append((s_txt, st, en))
    for m in WORD_PRICE_RE.finditer(clean):
        span = m.group(1).strip()
        if span:
            key = (m.start(1), m.end(1), span)
            if key not in seen:
                seen.add(key)
                candidates.append((span, m.start(1), m.end(1)))
    return candidates


def parse_price_value(span):
    s = span.lower().replace("\xa0", " ").replace("'", " ").replace("’", " ").strip()
    mult = 1.0
    if re.search(r"(миллион|мильон|милион|мил|млн|мл|лям|лимон|кк|(?:\d|\s)м\b)", s):
        mult = 1_000_000.0
    elif re.search(r"(тыс|тыщ|т\.?\s*р|(?:\d|\s)[кт]\.?\b)", s):
        mult = 1_000.0
    elif "полмиллиона" in s:
        return 500_000.0
    elif "сотку" in s or "сотка" in s:
        return 100_000.0
    elif "полтинник" in s:
        return 50_000.0
    m = re.search(r"\d+(?:[ ]\d{3})*(?:[.,]\d+)?", s)
    if m:
        num_str = m.group(0).replace(" ", "")
        if re.fullmatch(r"\d+(?:[.,]\d{3})+", num_str):
            val = float(re.sub(r"[.,]", "", num_str))
        else:
            val = float(num_str.replace(",", "."))
        return val * mult
    if "полтора" in s:
        return 1.5 * (mult if mult > 1 else 1_000_000.0)
    if mult > 1:
        return mult
    return 0.0


def clean_span(span):
    s = re.sub(r"[\r\n]+", " ", str(span)).strip()
    if s.endswith("?"):
        s = s[:-1].strip()
    return s if s else "NONE"


def build_features(df, is_train=True):
    rows = []
    for chat_idx, row in df.iterrows():
        msgs = json.loads(row["payload"])
        v = row["vertical"]
        target = str(row["target"]) if is_train else None
        total_msgs = len(msgs)
        buyer_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is False]
        seller_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is True]
        buyer_all = " ".join(t for _, t in buyer_msgs)

        seller_vals, seller_spans = [], set()
        for _, stext in seller_msgs:
            for sp, _, _ in extract_candidates(stext):
                seller_spans.add(sp)
                seller_vals.append(parse_price_value(sp))
        seller_max = max(seller_vals) if seller_vals else 0.0
        seller_min = min(seller_vals) if seller_vals else 0.0

        chat_cands = []
        for b_order, (m_idx, text) in enumerate(buyer_msgs):
            cands = extract_candidates(text)
            for span, start, end in cands:
                val = parse_price_value(span)
                chat_cands.append((m_idx, b_order, text, span, start, end, val, len(cands)))
        if not chat_cands:
            continue

        vals = [c[6] for c in chat_cands]
        max_val, min_val = max(vals), min(vals)
        sorted_vals = sorted(set(vals), reverse=True)
        unique_spans = len(set(c[3] for c in chat_cands))
        span_counts = {}
        for c in chat_cands:
            span_counts[c[3]] = span_counts.get(c[3], 0) + 1

        for c_order, (m_idx, b_order, text, span, start, end, val, msg_cand_cnt) in enumerate(chat_cands):
            left_ctx = text[max(0, start - 60):start]
            right_ctx = text[end:min(len(text), end + 60)]
            window_ctx = text[max(0, start - 40):min(len(text), end + 40)]

            l_words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]+", left_ctx.lower())[-3:]
            r_words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9\?]+", right_ctx.lower())[:3]
            l_tok = " ".join(f"L{k}_{w}" for k, w in enumerate(reversed(l_words), 1))
            r_tok = " ".join(f"R{k}_{w}" for k, w in enumerate(r_words, 1))
            lv_tok = " ".join(f"VL{k}_{v}_{w}" for k, w in enumerate(reversed(l_words[:2]), 1))
            rv_tok = " ".join(f"VR{k}_{v}_{w}" for k, w in enumerate(r_words[:2], 1))

            masked_msg = text[:start] + " TARGETPRICE " + text[end:]
            prev_msg = str(msgs[m_idx - 1].get("text", "")) if m_idx > 0 else ""
            prev_side = "SELLER" if (m_idx > 0 and msgs[m_idx - 1]["side"]) else "BUYER"
            next_msg = str(msgs[m_idx + 1].get("text", "")) if m_idx + 1 < total_msgs else ""
            next_side = "SELLER" if (m_idx + 1 < total_msgs and msgs[m_idx + 1]["side"]) else "BUYER"

            prev_s_msg = ""
            for k in range(m_idx - 1, -1, -1):
                if msgs[k]["side"] is True:
                    prev_s_msg = str(msgs[k].get("text", ""))
                    break

            is_digits = bool(re.fullmatch(r"\d+", span))
            digits_only = re.sub(r"\D", "", span)
            num_digits = len(digits_only)
            has_space = (" " in span) or ("\xa0" in span)
            has_dot = "." in span
            has_comma = "," in span
            has_apos = ("'" in span) or ("’" in span)
            has_mag = bool(re.search(UNIT_MAG, span, re.IGNORECASE))
            has_cur = bool(re.search(UNIT_CUR, span, re.IGNORECASE))
            is_word_only = not bool(re.search(r"\d", span))
            is_year = is_digits and len(span) == 4 and (1970 <= val <= 2028)
            is_vaz = is_digits and len(span) == 4 and (2101 <= val <= 2115)
            is_long_code = is_digits and num_digits >= 8
            is_leading_zero = is_digits and span.startswith("0") and len(span) > 1
            ends_00 = bool(re.search(r"00$", digits_only)) if digits_only else False
            ends_000 = bool(re.search(r"000$", digits_only)) if digits_only else False
            is_only_span = int(len(text.strip()) <= len(span) + 3)
            is_questionnaire = int("Задача составлена по" in text or "Вот подробности" in text or "анкете" in text)
            is_voice = int("<VOICE>" in text)
            is_time = int(bool(re.search(r"^\s*:\s*\d{2}", right_ctx)) or bool(re.search(r"\d{1,2}\s*:\s*$", left_ctx)))
            is_range_left = int(bool(re.match(r"^\s*[-–—]\s*\d", right_ctx)) or bool(re.match(r"^\s*до\s+\d", right_ctx, re.IGNORECASE)))
            is_range_right = int(bool(re.search(r"\d\s*[-–—]\s*$", left_ctx)) or bool(re.search(r"от\s+\d+\s+до\s*$", left_ctx, re.IGNORECASE)))
            is_attached_left_letter = int(start > 0 and text[start - 1].isalpha())
            is_attached_right_letter = int(end < len(text) and text[end].isalpha())

            ratio_seller_max = val / (seller_max + 1e-5) if seller_max > 0 else -1.0
            ratio_seller_min = val / (seller_min + 1e-5) if seller_min > 0 else -1.0
            span_shape = re.sub(r"\d", "d", span.lower())
            val_rank = sorted_vals.index(val)
            suf_clean = re.sub(r"^[\d ., '\xa0’]+", "", span.lower()).strip()
            seller_has_digit = int(len(seller_vals) > 0)
            val_count_in_chat = sum(1 for vv in vals if abs(vv - val) < 1e-3 and val > 0)
            is_auto_price_range = int(v == "Transport" and (30 <= val <= 15000 or 30000 <= val <= 20000000))
            is_realty_price_range = int(v == "Realty" and (1 <= val <= 100 or 10000 <= val <= 100000000))

            ctx_text = (
                f"VERT_{v} SHAPE_{span_shape} {l_tok} {r_tok} {lv_tok} {rv_tok} "
                f"{masked_msg[:300]} __PS__ {prev_s_msg[:120]} __P_{prev_side}__ {prev_msg[:100]} __N_{next_side}__ {next_msg[:100]}"
            )
            local_ctx = f"{v} {left_ctx[-30:]} TARGETPRICE {right_ctx[:30]}"

            num_feats = [
                np.log1p(max(val, 0.0)), np.log1p(max(max_val, 0.0)), np.log1p(max(min_val, 0.0)),
                val / (max_val + 1e-5), val_rank, int(val == max_val), int(val == min_val),
                len(chat_cands), unique_spans, span_counts[span], val_count_in_chat, msg_cand_cnt,
                c_order, c_order / max(len(chat_cands) - 1, 1), int(c_order == 0), int(c_order == len(chat_cands) - 1),
                m_idx, m_idx / max(total_msgs - 1, 1), b_order / max(len(buyer_msgs) - 1, 1),
                int(b_order == 0), int(b_order == len(buyer_msgs) - 1),
                total_msgs, len(buyer_msgs), len(seller_msgs),
                start / max(len(text), 1), end / max(len(text), 1), np.log1p(len(text)),
                len(span), num_digits, int(is_digits), int(has_space), int(has_dot), int(has_comma), int(has_apos),
                int(has_mag), int(has_cur), int(is_word_only), int(is_year), int(is_vaz),
                int(is_long_code), int(is_leading_zero), int(ends_00), int(ends_000),
                int(val < 10), int(10 <= val < 100), int(100 <= val < 1000), int(1000 <= val < 100000), int(val >= 100000),
                int(is_only_span), int(is_questionnaire), int(is_voice), is_time, is_range_left, is_range_right,
                is_attached_left_letter, is_attached_right_letter,
                seller_has_digit, np.log1p(max(seller_max, 0.0)), np.log1p(max(seller_min, 0.0)),
                ratio_seller_max, ratio_seller_min, int(span in seller_spans),
                int(0.3 <= ratio_seller_max <= 1.05) if seller_max > 0 else 0,
                int(bool(POS_LEFT_RE.search(left_ctx))), int(bool(NEG_LEFT_RE.search(left_ctx))),
                int(bool(POS_RIGHT_RE.search(right_ctx))), int(bool(NEG_RIGHT_RE.search(right_ctx))),
                int(bool(REJECT_RE.search(window_ctx))), int(bool(DISCOUNT_CTX_RE.search(window_ctx))),
                int(bool(BARGAIN_CTX_RE.search(text))), int(bool(BARGAIN_CTX_RE.search(buyer_all))),
                int("?" in right_ctx[:15]), int("?" in text),
                int(len(suf_clean) > 0),
                is_auto_price_range, is_realty_price_range,
                int(v == "Goods"), int(v == "Transport"), int(v == "Realty"), int(v == "Services"),
            ]
            rows.append({
                "chat_idx": chat_idx, "chat_id": row["chat_id"], "vertical": v,
                "span": span, "val": val, "ctx_text": ctx_text, "local_ctx": local_ctx,
                "num_feats": num_feats, "label": int(span == target) if is_train else 0,
            })
    return pd.DataFrame(rows)


def predict_with_thresholds(df, best_df, thresholds):
    preds = []
    for idx, row in df.iterrows():
        v = row["vertical"]
        if idx in best_df.index and best_df.loc[idx, "prob"] >= thresholds[v]:
            preds.append(clean_span(best_df.loc[idx, "span"]))
        else:
            preds.append("NONE")
    return preds


def tune_thresholds(df, best_df):
    best_th = {}
    for v in VERTICALS:
        best_f1, best_t = -1.0, 0.5
        sub_df = df[df["vertical"] == v]
        y_true = sub_df["target"].astype(str).values
        for t in np.linspace(0.20, 0.65, 46):
            preds_v = [
                clean_span(best_df.loc[idx, "span"])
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


train = pd.read_csv("data/train.csv", dtype={"chat_id": str}).drop_duplicates(subset=["chat_id"], keep="last").reset_index(drop=True)
val = pd.read_csv("data/val.csv", dtype={"chat_id": str})
test = pd.read_csv("data/test.csv", dtype={"chat_id": str})
tv = pd.concat([train, val], ignore_index=True)

print("Собираю признаки...")
tv_cands = build_features(tv, is_train=True)
te_cands = build_features(test, is_train=False)

vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[?₽$€]")
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=40000, sublinear_tf=True)
scaler = StandardScaler()

X_tv_txt = hstack([vw.fit_transform(tv_cands["ctx_text"]), vc.fit_transform(tv_cands["local_ctx"])]).tocsr()
X_te_txt = hstack([vw.transform(te_cands["ctx_text"]), vc.transform(te_cands["local_ctx"])]).tocsr()

X_tv_all = hstack([X_tv_txt, csr_matrix(scaler.fit_transform(np.vstack(tv_cands["num_feats"].values).astype(np.float32)))]).tocsr()
X_te_all = hstack([X_te_txt, csr_matrix(scaler.transform(np.vstack(te_cands["num_feats"].values).astype(np.float32)))]).tocsr()

y_tv = tv_cands["label"].values
groups_tv = tv_cands["chat_id"].values
gkf = GroupKFold(n_splits=5)

oof_probs = np.zeros(len(tv_cands), dtype=np.float32)
te_probs = np.zeros(len(te_cands), dtype=np.float32)

print("Обучаю 5 моделей (подожди 3-4 минуты)...")
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tv_all, y_tv, groups_tv)):
    print(f"  Фолд {fold + 1}/5...")
    model = LogisticRegression(C=2.0, solver="lbfgs", tol=1e-3, max_iter=300)
    model.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_probs[va_i] = model.predict_proba(X_tv_all[va_i])[:, 1]
    te_probs += model.predict_proba(X_te_all)[:, 1] / 5.0

tv_cands["prob"] = oof_probs
best_tv = tv_cands.loc[tv_cands.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")

best_thresholds = tune_thresholds(tv, best_tv)
oof_preds = predict_with_thresholds(tv, best_tv, best_thresholds)
m_oof, s_oof = compute_macro_f1(tv, oof_preds)

print(f"\nПороги по OOF (train+val): {best_thresholds}")
print(f"OOF Macro-F1 (23487 чатов): {m_oof:.4f}")
for v, score in s_oof.items():
    print(f"  {v:10s}: {score:.4f}")

te_cands["prob"] = te_probs
best_te = te_cands.loc[te_cands.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")
test_preds = predict_with_thresholds(test, best_te, best_thresholds)

submission = pd.DataFrame({
    "chat_id": test["chat_id"],
    "target_price": test_preds,
})
submission.to_csv("answer_v2.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

check = pd.read_csv("answer_v2.csv", dtype=str, keep_default_na=False)
assert list(check.columns) == ["chat_id", "target_price"]
assert len(check) == len(test)
assert check["chat_id"].nunique() == len(test)
assert set(check["chat_id"]) == set(test["chat_id"])
assert (check["target_price"].str.strip() == "").sum() == 0
assert (check["target_price"].str.contains(r"[\r\n]", regex=True)).sum() == 0

print("\nФайл answer_v2.csv готов! Строк:", len(check))
test_check = test[["vertical"]].copy()
test_check["pred"] = test_preds
for v in VERTICALS:
    tr_n = (tv.loc[tv["vertical"] == v, "target"] == "NONE").mean()
    te_n = (test_check.loc[test_check["vertical"] == v, "pred"] == "NONE").mean()
    cnt = (test_check.loc[test_check["vertical"] == v, "pred"] != "NONE").sum()
    print(f"  {v:10s}: train+val_NONE={tr_n:.1%} | test_pred_NONE={te_n:.1%} ({cnt} с ценой)")