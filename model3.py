import csv
import json
import re
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from metrics import compute_macro_f1

warnings.filterwarnings("ignore", category=FutureWarning)

VERTICALS = ["Goods", "Transport", "Realty", "Services"]

NUM_PATTERN = r"\d+(?:(?:[ \xa0'’]\d{3})+|[.,]\d{3}(?:[., \xa0]\d{3})*|[.,]\d+)?"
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
    rf"|м\.?л\.?{BEFORE_RUB_OR_END}"
    rf"|млн\.?{BEFORE_RUB_OR_END}"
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
    rf"(?<!\d)({NUM_PATTERN}(?:[ \xa0]*\.?[ \xa0]*{UNIT_MAG}(?:[ \xa0]+\d{{1,3}}(?:[ \xa0]*{UNIT_MAG})?)?(?:[ \xa0]*{UNIT_CUR})?|[ \xa0]*{UNIT_CUR})?)",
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

UNICODE_ESC_RE = re.compile(r"\\u[0-9a-fA-F]{4}")
TAG_RE = re.compile(r"<[^>]+>")

POS_LEFT_RE = re.compile(
    r"(за|до|максимум|макс|бюджет|отдадите|отдашь|заберу|забрал|готов|дам|предлагаю|предложу|рассмотрю|куплю|край|около|районе|райне|налич|на руках|цен[аеу]|вижу\s+в|не\s+более|ближе\s+к|могу|потяну|устроит|крайняя|давай|давайте|лимит|сумма|рассчитываю\s+на|ориентир|ставлю|предложение|хотелось\s+бы|не\s+ниже|не\s+дороже|итого|по)\s*$",
    re.IGNORECASE,
)
NEG_LEFT_RE = re.compile(
    r"(скидк|скинет|скинуть|скинь|уступит|доплат|доставк|пересыл|пробег|год|этаж|комнат|размер|объем|объём|вес|возраст|диаметр|высота|ширина|длина|площадь|метрах|числа|через|после|ваз|газ|уаз|бмв|тн\s*вэд|артикул|номер|тел|звоните|серия|модель|выпуск|кузов|дом|кв\.?|подъезд|офис|аванс|залог|предоплат|взнос|рассрочк|ипотек|кредит|комисси|налог|процент|id|vin|вин|форм[ауы]|шкаф|мш|gtx|rtx|rx|ryzen|intel|core|iphone|samsung|redmi|poco|подарок|обозначил|выставлял|покупал|брал|стоил)\s*$",
    re.IGNORECASE,
)
NEG_RIGHT_RE = re.compile(
    r"^\s*(скид|доплат|достав|пересыл|пробег|тыс\.?\s*км|км|год|г\.|г\b|гв|г\.в|лет|мес|дн|дней|дня|час|мин|сек|этаж|кв|м2|м²|метр|см|мм|кг|гр|гб|тб|gb|tb|w\b|вт|л\b|л\.с|лс|шт|штук|пар|раз|чел|комн|сот|га\b|%|проц|январ|феврал|март|апрел|мая|май|июн|июл|август|сентябр|октябр|ноябр|декабр|числ|:|ч\b|с\b|до\s+\d+:|дорого|многоват|не\s+готов|не\s+потяну|/\s*кг)",
    re.IGNORECASE,
)
POS_RIGHT_RE = re.compile(
    r"^\s*(\?|отдадите|отдашь|заберу|забрал|готов|куплю|рассмотрю|предлагаю|устроит|норм|максимум|край|налич|сразу|сегодня|завтра|могу|возьму|бы|приобрел|по\s+рукам|забрали|уйдет|уйдёт|отдай|нормуль|устроило|пойдёт|пойдет|ок\b)",
    re.IGNORECASE,
)
REJECT_RE = re.compile(
    r"(не\s+готов|не\s+дам|не\s+потяну|не\s+могу|дорого|многоват|ошибся|ошиблась|передумал|не\s+устроит|не\s+вариант|дороже|меньше\s+не|ниже\s+не|не\s+подходит|поищем\s+ещ|повеселили|смешно|не\s+выйдет)",
    re.IGNORECASE,
)
DISCOUNT_CTX_RE = re.compile(
    r"(скидк|скинуть|скинете|скиньте|сброс|доплат|доставк|пересыл|аванс|залог|предоплат|комисси|налог|торговаться\s+на|уступить\s+на|кредит|ипотек|займ)",
    re.IGNORECASE,
)
OTHER_PRICE_RE = re.compile(
    r"(покупал[аи]?|выставлял[аи]?|обозначил|предлагали|что\s+за\s+цена|в\s+магазине|рыночная|новая\s+стоит|другой\s+мастер|другой\s+специалист|подарок|приедут\s+смотреть)",
    re.IGNORECASE,
)
BUYOUT_RE = re.compile(
    r"(выкуп|примете|примите|ломбард|оцените|скупк|возьм[её]те|за\s+сколько\s+возьм|предложите\s+за|не\s+отдам)",
    re.IGNORECASE,
)
BARGAIN_CTX_RE = re.compile(
    r"(торг|уступит|отдадит|отдашь|заберу|куплю|бюджет|максимум|край|готов|предлагаю|предлож|цену\s+вижу|на\s+руках|наличк|рассмотрю|дам\s+\d|хотелось\s+бы\s+(?:до|не)|сколько\s+уступит|последняя\s+цена|примете|рассчитывал)",
    re.IGNORECASE,
)
DATE_RE = re.compile(r"^(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])$")
UNIT_PRICE_RIGHT_RE = re.compile(
    r"^\s*(?:за\s+(?:шт|штук|кв|м2|м²|метр|кг|шприц|час|урок|день|мес|чел)|/(?:кг|шт|м2|час|мес))",
    re.IGNORECASE,
)
TECH_CTX_RE = re.compile(
    r"(gtx|rtx|rx\s*\d|ryzen|intel|core|ddr|ssd|hdd|gb|гб|tb|тб|оператив|проц|видеокарт|айфон|iphone|samsung|redmi|xiaomi|poco|ps4|ps5|xbox)",
    re.IGNORECASE,
)


def mask_noise(text):
    clean = TAG_RE.sub(lambda m: " " * len(m.group(0)), text)
    clean = UNICODE_ESC_RE.sub(lambda m: " " * len(m.group(0)), clean)
    return clean


def strip_noise(text):
    clean = TAG_RE.sub(" ", text)
    clean = UNICODE_ESC_RE.sub(" ", clean)
    return clean


def extract_candidates(text):
    clean = mask_noise(text)
    candidates = []
    seen = set()
    for m in PRICE_RE.finditer(clean):
        span = m.group(1).strip()
        start = m.start(1)
        end = start + len(span)
        if re.fullmatch(r"\d+(?:[.,]\d+)?", span) and end < len(clean) and re.match(r"[a-zA-Z]", clean[end]):
            continue
        variants = []
        if span.endswith("."):
            sc = span.rstrip(".")
            if sc:
                variants.append((sc, start, start + len(sc)))
            if re.search(r"(?:т\.?\s*р\.|тр\.|тыс\.|млн\.|руб\.)$", span, re.IGNORECASE):
                variants.append((span, start, end))
        else:
            variants.append((span, start, end))
        base_span = variants[0][0]
        m_single = re.match(rf"^({NUM_PATTERN})[ \xa0]+([мткр]\.?)$", base_span, re.IGNORECASE)
        if m_single:
            base = m_single.group(1)
            variants.append((base, start, start + len(base)))
        m_comp = re.match(rf"^({NUM_PATTERN}[ \xa0]*(?:млн\.?|мл\.?|м\.л\.?|мил\.?|лям\w*|м))[ \xa0]+(\d{{1,3}})(.*)$", base_span, re.IGNORECASE)
        if m_comp:
            p1 = m_comp.group(1)
            variants.append((p1, start, start + len(p1)))
        for s_txt, st, en in variants:
            s_txt = s_txt.strip()
            if not s_txt:
                continue
            key = (st, en, s_txt)
            if key not in seen:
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
    if re.search(r"(миллион|мильон|милион|мил|млн|м\.?л|лям|лимон|кк|(?:\d|\s)м\b)", s):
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
    chat_texts = []
    chat_ids = []
    chat_labels = []
    for chat_idx, row in df.iterrows():
        msgs = json.loads(row["payload"])
        v = row["vertical"]
        target = str(row["target"]) if is_train else None
        total_msgs = len(msgs)
        buyer_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is False]
        seller_msgs = [(i, str(m.get("text", ""))) for i, m in enumerate(msgs) if m["side"] is True]
        buyer_all = " ".join(strip_noise(t) for _, t in buyer_msgs)
        seller_all = " ".join(strip_noise(t) for _, t in seller_msgs)

        chat_texts.append(f"VERT_{v} B: {buyer_all[:1400]} S: {seller_all[:700]}")
        chat_ids.append(row["chat_id"])
        chat_labels.append(int(target != "NONE") if is_train else 0)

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
        val_has_unit = {}
        for c in chat_cands:
            sp, vv = c[3], c[6]
            span_counts[sp] = span_counts.get(sp, 0) + 1
            if bool(re.search(UNIT_MAG, sp, re.IGNORECASE)) or bool(re.search(UNIT_CUR, sp, re.IGNORECASE)):
                val_has_unit[round(vv, 2)] = True
        is_buyout_chat = int(bool(BUYOUT_RE.search(buyer_all)) or bool(re.search(r"выкуп|ломбард|скупк", seller_all, re.IGNORECASE)))
        is_bargain_chat = int(bool(BARGAIN_CTX_RE.search(buyer_all)))
        has_tech_chat = int(bool(TECH_CTX_RE.search(buyer_all)))
        all_has_q = int("Задача составлена по" in buyer_all or "Вот подробности" in buyer_all or "анкете" in buyer_all)

        for c_order, (m_idx, b_order, text, span, start, end, val, msg_cand_cnt) in enumerate(chat_cands):
            clean_txt = mask_noise(text)
            left_ctx = clean_txt[max(0, start - 65):start]
            right_ctx = clean_txt[end:min(len(clean_txt), end + 65)]
            window_ctx = clean_txt[max(0, start - 45):min(len(clean_txt), end + 45)]

            l_words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]+", left_ctx.lower())[-3:]
            r_words = re.findall(r"[а-яА-ЯёЁa-zA-Z0-9\?]+", right_ctx.lower())[:3]
            l_tok = " ".join(f"L{k}_{w}" for k, w in enumerate(reversed(l_words), 1))
            r_tok = " ".join(f"R{k}_{w}" for k, w in enumerate(r_words, 1))
            lv_tok = " ".join(f"VL{k}_{v}_{w}" for k, w in enumerate(reversed(l_words[:2]), 1))
            rv_tok = " ".join(f"VR{k}_{v}_{w}" for k, w in enumerate(r_words[:2], 1))

            masked_msg = re.sub(r"\s+", " ", (clean_txt[:start] + " TARGETPRICE " + clean_txt[end:]).strip())
            prev_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[m_idx - 1].get("text", "")))) if m_idx > 0 else ""
            prev_side = "SELLER" if (m_idx > 0 and msgs[m_idx - 1]["side"]) else "BUYER"
            next_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[m_idx + 1].get("text", "")))) if m_idx + 1 < total_msgs else ""
            next_side = "SELLER" if (m_idx + 1 < total_msgs and msgs[m_idx + 1]["side"]) else "BUYER"

            prev_s_msg = ""
            for k in range(m_idx - 1, -1, -1):
                if msgs[k]["side"] is True:
                    prev_s_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[k].get("text", ""))))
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
            is_date = int(bool(DATE_RE.fullmatch(span)))
            is_long_code = is_digits and num_digits >= 8
            is_leading_zero = is_digits and span.startswith("0") and len(span) > 1
            ends_dot = int(span.endswith("."))
            ends_00 = bool(re.search(r"00$", digits_only)) if digits_only else False
            ends_000 = bool(re.search(r"000$", digits_only)) if digits_only else False
            is_only_span = int(len(clean_txt.strip()) <= len(span) + 3)
            is_questionnaire = int("Задача составлена по" in text or "Вот подробности" in text or "анкете" in text)
            is_voice = int("<VOICE>" in text)
            is_time = int(bool(re.search(r"^\s*:\s*\d{2}", right_ctx)) or bool(re.search(r"\d{1,2}\s*:\s*$", left_ctx)))
            is_range_left = int(bool(re.match(r"^\s*[-–—]\s*\d", right_ctx)) or bool(re.match(r"^\s*до\s+\d", right_ctx, re.IGNORECASE)))
            is_range_right = int(bool(re.search(r"\d\s*[-–—]\s*$", left_ctx)) or bool(re.search(r"от\s+\d+\s+до\s*$", left_ctx, re.IGNORECASE)))
            is_attached_left_letter = int(start > 0 and clean_txt[start - 1].isalpha())
            is_attached_right_letter = int(end < len(clean_txt) and clean_txt[end].isalpha())

            other_same_val_has_unit = int((not has_mag and not has_cur) and val_has_unit.get(round(val, 2), False))
            later_vals = [c[6] for c in chat_cands[c_order + 1:]]
            has_later_higher = int(any(lv > val for lv in later_vals))
            ratio_seller_max = val / (seller_max + 1e-5) if seller_max > 0 else -1.0
            ratio_seller_min = val / (seller_min + 1e-5) if seller_min > 0 else -1.0
            span_shape = re.sub(r"\d", "d", span.lower())
            val_rank = sorted_vals.index(val)
            suf_clean = re.sub(r"^[\d ., '\xa0’]+", "", span.lower()).strip()
            seller_has_digit = int(len(seller_vals) > 0)
            val_count_in_chat = sum(1 for vv in vals if abs(vv - val) < 1e-3 and val > 0)

            ctx_text = (
                f"VERT_{v} SHAPE_{span_shape} {l_tok} {r_tok} {lv_tok} {rv_tok} "
                f"{masked_msg[:280]} __PS__ {prev_s_msg[:120]} __P_{prev_side}__ {prev_msg[:100]} __N_{next_side}__ {next_msg[:100]}"
            )
            local_ctx = f"{v} {left_ctx[-30:]} TARGETPRICE {right_ctx[:30]}"

            num_feats = [
                np.log1p(max(val, 0.0)), np.log1p(max(max_val, 0.0)), np.log1p(max(min_val, 0.0)),
                val / (max_val + 1e-5), val_rank, int(val == max_val), int(val == min_val),
                has_later_higher, other_same_val_has_unit,
                len(chat_cands), unique_spans, span_counts[span], val_count_in_chat, msg_cand_cnt,
                c_order, c_order / max(len(chat_cands) - 1, 1), int(c_order == 0), int(c_order == len(chat_cands) - 1),
                m_idx, m_idx / max(total_msgs - 1, 1), b_order / max(len(buyer_msgs) - 1, 1),
                int(b_order == 0), int(b_order == len(buyer_msgs) - 1),
                total_msgs, len(buyer_msgs), len(seller_msgs),
                start / max(len(text), 1), end / max(len(text), 1), np.log1p(len(text)),
                len(span), num_digits, int(is_digits), int(has_space), int(has_dot), int(has_comma), int(has_apos),
                ends_dot, int(has_mag), int(has_cur), int(is_word_only), int(is_year), int(is_vaz), is_date,
                int(is_long_code), int(is_leading_zero), int(ends_00), int(ends_000),
                int(val < 10), int(10 <= val < 100), int(100 <= val < 1000), int(1000 <= val < 100000), int(val >= 100000),
                int(is_only_span), int(is_questionnaire), all_has_q, int(is_voice), is_time,
                is_range_left, is_range_right, is_attached_left_letter, is_attached_right_letter,
                is_buyout_chat, is_bargain_chat, has_tech_chat,
                seller_has_digit, np.log1p(max(seller_max, 0.0)), np.log1p(max(seller_min, 0.0)),
                ratio_seller_max, ratio_seller_min, int(span in seller_spans),
                int(0.3 <= ratio_seller_max <= 1.05) if seller_max > 0 else 0,
                int(bool(POS_LEFT_RE.search(left_ctx))), int(bool(NEG_LEFT_RE.search(left_ctx))),
                int(bool(POS_RIGHT_RE.search(right_ctx))), int(bool(NEG_RIGHT_RE.search(right_ctx))),
                int(bool(REJECT_RE.search(window_ctx))), int(bool(DISCOUNT_CTX_RE.search(window_ctx))),
                int(bool(OTHER_PRICE_RE.search(window_ctx))), int(bool(UNIT_PRICE_RIGHT_RE.search(right_ctx))),
                int(bool(BARGAIN_CTX_RE.search(text))), int(bool(BARGAIN_CTX_RE.search(buyer_all))),
                int("?" in right_ctx[:15]), int("?" in text),
                int(len(suf_clean) > 0),
                int(v == "Goods"), int(v == "Transport"), int(v == "Realty"), int(v == "Services"),
                int(v == "Services" and is_buyout_chat),
                int(v == "Services" and is_questionnaire),
                int(v == "Transport" and (30 <= val <= 15000 or 30000 <= val <= 20000000)),
                int(v == "Realty" and (1 <= val <= 100 or 10000 <= val <= 100000000)),
            ]
            rows.append({
                "chat_idx": chat_idx, "chat_id": row["chat_id"], "vertical": v,
                "span": span, "val": val, "ctx_text": ctx_text, "local_ctx": local_ctx,
                "num_feats": num_feats, "label": int(span == target) if is_train else 0,
                "chat_has_pos": int(target != "NONE") if is_train else 0,
            })
    chat_df = pd.DataFrame({
        "chat_idx": df.index.values, "chat_id": chat_ids,
        "chat_text": chat_texts, "chat_label": chat_labels,
    })
    return pd.DataFrame(rows), chat_df


def make_stage2(cands_df, num_mat, chat_p_arr, chat_rc_arr, p_lr, p_sgd, p_rc, p_cond):
    chat_p = cands_df["chat_idx"].map(pd.Series(chat_p_arr)).values
    chat_rc = cands_df["chat_idx"].map(pd.Series(chat_rc_arr)).values
    df = pd.DataFrame({
        "chat_idx": cands_df["chat_idx"].values,
        "val": cands_df["val"].values,
        "p_lr": p_lr, "p_sgd": p_sgd, "p_rc": p_rc, "p_cond": p_cond,
        "chat_p": chat_p, "chat_rc": chat_rc,
    })
    g = df.groupby("chat_idx")
    max_lr = g["p_lr"].transform("max")
    sum_lr = g["p_lr"].transform("sum")
    mean_lr = g["p_lr"].transform("mean")
    max_sgd = g["p_sgd"].transform("max")
    max_rc = g["p_rc"].transform("max")
    max_cond = g["p_cond"].transform("max")
    rank_lr = g["p_lr"].rank(ascending=False, method="first")
    df["non1"] = np.where(rank_lr == 1, -1.0, df["p_lr"])
    sec_lr = df.groupby("chat_idx")["non1"].transform("max").clip(lower=0.0)
    df["pv15"] = np.where(df["p_lr"] >= 0.15, df["val"], -1.0)
    is_mp15 = ((df["p_lr"] >= 0.15) & (df["val"] == df.groupby("chat_idx")["pv15"].transform("max"))).astype(np.float32)
    df["pv30"] = np.where(df["p_lr"] >= 0.30, df["val"], -1.0)
    is_mp30 = ((df["p_lr"] >= 0.30) & (df["val"] == df.groupby("chat_idx")["pv30"].transform("max"))).astype(np.float32)
    extra = np.column_stack([
        p_lr, p_sgd, p_rc, p_cond, chat_p, chat_rc,
        max_lr.values, sum_lr.values, mean_lr.values,
        (p_lr - max_lr.values), (p_lr / (sum_lr.values + 1e-5)),
        (p_lr - sec_lr.values), rank_lr.values,
        (p_sgd - max_sgd.values), (p_rc - max_rc.values), (p_cond - max_cond.values),
        is_mp15.values, is_mp30.values, (p_lr * chat_p),
    ]).astype(np.float32)
    return np.hstack([num_mat, extra])


def predict_with_thresholds(df, best_df, thresholds):
    prob_map = best_df["prob"].to_dict()
    span_map = best_df["span"].to_dict()
    preds = []
    for idx, v in zip(df.index, df["vertical"]):
        if idx in prob_map and prob_map[idx] >= thresholds[v]:
            preds.append(clean_span(span_map[idx]))
        else:
            preds.append("NONE")
    return preds


def tune_thresholds(df, best_df):
    best_th = {}
    prob_map = best_df["prob"].to_dict()
    span_map = best_df["span"].to_dict()
    grid = np.linspace(0.20, 0.70, 51)
    for v in VERTICALS:
        sub_idx = df.index[df["vertical"] == v].tolist()
        y_true = df.loc[sub_idx, "target"].astype(str).tolist()
        probs = np.array([prob_map.get(i, -1.0) for i in sub_idx])
        spans = [clean_span(span_map[i]) if i in span_map else "NONE" for i in sub_idx]
        is_pos = np.array([y != "NONE" for y in y_true])
        is_exact = np.array([(y != "NONE") and (p == y) for y, p in zip(y_true, spans)])
        T = int(is_pos.sum())
        f1s = []
        for t in grid:
            mask = probs >= t
            P = int(mask.sum())
            C = int((mask & is_exact).sum())
            f1s.append((2 * C) / (P + T) if (P + T) > 0 else 0.0)
        f1s = np.array(f1s)
        smooth = np.array([
            0.25 * f1s[max(0, k - 1)] + 0.5 * f1s[k] + 0.25 * f1s[min(len(f1s) - 1, k + 1)]
            for k in range(len(f1s))
        ])
        best_th[v] = round(float(grid[int(np.argmax(smooth))]), 3)
    return best_th


def eval_probs(tv_df, cands_df, probs):
    tmp = cands_df[["chat_idx", "span"]].copy()
    tmp["prob"] = probs
    best_df = tmp.loc[tmp.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")
    th = tune_thresholds(tv_df, best_df)
    preds = predict_with_thresholds(tv_df, best_df, th)
    macro, by_v = compute_macro_f1(tv_df, preds)
    return macro, by_v, th


train = pd.read_csv("data/train.csv", dtype={"chat_id": str})
val = pd.read_csv("data/val.csv", dtype={"chat_id": str})
test = pd.read_csv("data/test.csv", dtype={"chat_id": str}).reset_index(drop=True)
tv = pd.concat([train, val], ignore_index=True).drop_duplicates(subset=["chat_id"], keep="last").reset_index(drop=True)

print("Собираю кандидатов и признаки...")
tv_cands, tv_chats = build_features(tv, is_train=True)
te_cands, te_chats = build_features(test, is_train=False)
print(f"Кандидатов: train+val={len(tv_cands)}, test={len(te_cands)}")

vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=65000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[?₽$€]")
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=45000, sublinear_tf=True)
v_chat = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
scaler = StandardScaler()

X_tv_txt = hstack([vw.fit_transform(tv_cands["ctx_text"]), vc.fit_transform(tv_cands["local_ctx"])]).tocsr()
X_te_txt = hstack([vw.transform(te_cands["ctx_text"]), vc.transform(te_cands["local_ctx"])]).tocsr()
X_tv_num = np.vstack(tv_cands["num_feats"].values).astype(np.float32)
X_te_num = np.vstack(te_cands["num_feats"].values).astype(np.float32)
X_tv_all = hstack([X_tv_txt, csr_matrix(scaler.fit_transform(X_tv_num))]).tocsr()
X_te_all = hstack([X_te_txt, csr_matrix(scaler.transform(X_te_num))]).tocsr()
X_tv_chat = v_chat.fit_transform(tv_chats["chat_text"])
X_te_chat = v_chat.transform(te_chats["chat_text"])

y_tv = tv_cands["label"].values
pos_mask = tv_cands["chat_has_pos"].values == 1
groups_tv = tv_cands["chat_id"].values
gkf = GroupKFold(n_splits=5)

oof_lr = np.zeros(len(tv_cands), dtype=np.float32)
te_lr = np.zeros(len(te_cands), dtype=np.float32)
oof_sgd = np.zeros(len(tv_cands), dtype=np.float32)
te_sgd = np.zeros(len(te_cands), dtype=np.float32)
oof_rc = np.zeros(len(tv_cands), dtype=np.float32)
te_rc = np.zeros(len(te_cands), dtype=np.float32)
oof_cond = np.zeros(len(tv_cands), dtype=np.float32)
te_cond = np.zeros(len(te_cands), dtype=np.float32)
fold_ids = np.zeros(len(tv_cands), dtype=np.int32)

print("Этап 1: обучаю 5 фолдов (3-4 минуты)...")
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tv_all, y_tv, groups_tv)):
    print(f"  Этап 1, фолд {fold + 1}/5...")
    fold_ids[va_i] = fold

    m_lr = LogisticRegression(C=2.0, solver="lbfgs", tol=1e-3, max_iter=300)
    m_lr.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_lr[va_i] = m_lr.predict_proba(X_tv_all[va_i])[:, 1]
    te_lr += m_lr.predict_proba(X_te_all)[:, 1] / 5.0

    m_sgd = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=100, random_state=42 + fold)
    m_sgd.fit(X_tv_txt[tr_i], y_tv[tr_i])
    oof_sgd[va_i] = m_sgd.predict_proba(X_tv_txt[va_i])[:, 1]
    te_sgd += m_sgd.predict_proba(X_te_txt)[:, 1] / 5.0

    m_rc = RidgeClassifier(alpha=2.5)
    m_rc.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_rc[va_i] = m_rc.decision_function(X_tv_all[va_i])
    te_rc += m_rc.decision_function(X_te_all) / 5.0

    tr_pos = tr_i[pos_mask[tr_i]]
    m_cond = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=100, random_state=100 + fold)
    m_cond.fit(X_tv_all[tr_pos], y_tv[tr_pos])
    oof_cond[va_i] = m_cond.predict_proba(X_tv_all[va_i])[:, 1]
    te_cond += m_cond.predict_proba(X_te_all)[:, 1] / 5.0

chat_fold_map = dict(zip(tv_cands["chat_id"].values, fold_ids))
tv_chat_folds = np.array([chat_fold_map.get(cid, i % 5) for i, cid in enumerate(tv_chats["chat_id"].values)])
y_chat = tv_chats["chat_label"].values

oof_chat_p = np.zeros(len(tv_chats), dtype=np.float32)
te_chat_p = np.zeros(len(te_chats), dtype=np.float32)
oof_chat_rc = np.zeros(len(tv_chats), dtype=np.float32)
te_chat_rc = np.zeros(len(te_chats), dtype=np.float32)

for fold in range(5):
    tr_i = np.where(tv_chat_folds != fold)[0]
    va_i = np.where(tv_chat_folds == fold)[0]
    mc = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=100, random_state=42 + fold)
    mc.fit(X_tv_chat[tr_i], y_chat[tr_i])
    oof_chat_p[va_i] = mc.predict_proba(X_tv_chat[va_i])[:, 1]
    te_chat_p += mc.predict_proba(X_te_chat)[:, 1] / 5.0

    mcr = RidgeClassifier(alpha=2.5)
    mcr.fit(X_tv_chat[tr_i], y_chat[tr_i])
    oof_chat_rc[va_i] = mcr.decision_function(X_tv_chat[va_i])
    te_chat_rc += mcr.decision_function(X_te_chat) / 5.0

X2_tv = make_stage2(tv_cands, X_tv_num, oof_chat_p, oof_chat_rc, oof_lr, oof_sgd, oof_rc, oof_cond)
X2_te = make_stage2(te_cands, X_te_num, te_chat_p, te_chat_rc, te_lr, te_sgd, te_rc, te_cond)

print("Этап 2: обучаю градиентный бустинг HGB...")
oof_hgb = np.zeros(len(tv_cands), dtype=np.float32)
te_hgb = np.zeros(len(te_cands), dtype=np.float32)
for fold in range(5):
    tr_i = np.where(fold_ids != fold)[0]
    va_i = np.where(fold_ids == fold)[0]
    hgb = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=3.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42 + fold,
    )
    hgb.fit(X2_tv[tr_i], y_tv[tr_i])
    oof_hgb[va_i] = hgb.predict_proba(X2_tv[va_i])[:, 1]
    te_hgb += hgb.predict_proba(X2_te)[:, 1] / 5.0

options = [
    ("LogReg", oof_lr, te_lr),
    ("HGB", oof_hgb, te_hgb),
    ("Blend 0.7 HGB + 0.3 LR", 0.7 * oof_hgb + 0.3 * oof_lr, 0.7 * te_hgb + 0.3 * te_lr),
    ("Blend 0.5 HGB + 0.5 LR", 0.5 * oof_hgb + 0.5 * oof_lr, 0.5 * te_hgb + 0.5 * te_lr),
    ("Blend 0.3 HGB + 0.7 LR", 0.3 * oof_hgb + 0.7 * oof_lr, 0.3 * te_hgb + 0.7 * te_lr),
]

best_result = None
print("\nСравнение на OOF (train+val):")
for name, oof_p, te_p in options:
    m, by_v, th = eval_probs(tv, tv_cands, oof_p)
    parts = ", ".join(f"{k}={v:.4f}" for k, v in by_v.items())
    print(f"  {name:24s}: {m:.4f} | {parts}")
    if best_result is None or m > best_result[0]:
        best_result = (m, name, by_v, th, te_p)

best_m, best_name, best_by_v, best_th, best_te_p = best_result
print(f"\nВыбрано: {best_name} | OOF Macro-F1: {best_m:.4f}")
print(f"Пороги: {best_th}")

te_cands["prob"] = best_te_p
best_te = te_cands.loc[te_cands.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")
test_preds = predict_with_thresholds(test, best_te, best_th)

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
assert (check["target_price"].str.contains(r"[\r\n]", regex=True)).sum() == 0

print("\nФайл answer.csv готов! Строк:", len(check))
test_check = test[["vertical"]].copy()
test_check["pred"] = test_preds
for v in VERTICALS:
    tr_n = (tv.loc[tv["vertical"] == v, "target"] == "NONE").mean()
    te_n = (test_check.loc[test_check["vertical"] == v, "pred"] == "NONE").mean()
    cnt = (test_check.loc[test_check["vertical"] == v, "pred"] != "NONE").sum()
    print(f"  {v:10s}: train+val_NONE={tr_n:.1%} | test_pred_NONE={te_n:.1%} ({cnt} с ценой)")