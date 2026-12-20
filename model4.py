import csv
import json
import re
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from metrics import compute_macro_f1

warnings.filterwarnings("ignore")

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
    r"(за|до|максимум|макс|бюджет|отдадите|отдашь|заберу|забрал|готов|дам|предлагаю|предложу|рассмотрю|куплю|край|около|районе|райне|налич|на руках|цен[аеу]|вижу\s+в|не\s+более|ближе\s+к|могу|потяну|устроит|крайняя|давай|давайте|лимит|сумма|рассчитываю\s+на|ориентир|ставлю|предложение|хотелось\s+бы|не\s+ниже|не\s+дороже|итого|по|предел\w*|верхн\w*|готов\w*\s+дать)\s*$",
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
    r"^\s*(\?|отдадите|отдашь|заберу|забрал|готов|куплю|рассмотрю|предлагаю|устроит|норм|максимум|край|налич|сразу|сегодня|завтра|могу|возьму|бы|приобрел|по\s+рукам|забрали|уйдет|уйдёт|отдай|нормуль|устроило|пойдёт|пойдет|ок\b|поедете|сделаете|сдадите)",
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
    r"(торг|уступит|отдадит|отдашь|заберу|куплю|бюджет|максимум|край|готов|предлагаю|предлож|цену\s+вижу|на\s+руках|наличк|рассмотрю|дам\s+\d|хотелось\s+бы\s+(?:до|не)|сколько\s+уступит|последняя\s+цена|примете|рассчитывал|поедете|сделаете|сдадите)",
    re.IGNORECASE,
)
SELLER_BARGAIN_REPLY_RE = re.compile(
    r"(^|\s)(нет|не\s+отдам|не\s+интерес|мало|маловат|низк|минимум|край|торга\s+нет|без\s+торг|не\s+уступ|скин|по\s+рукам|забирай|приезжай|хорошо|согласен|согласна|давайте|договорились|собственник|подумаю)",
    re.IGNORECASE,
)
DATE_RE = re.compile(r"^(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])$")
TIME_COMMA_DOT_RE = re.compile(r"^[012]?\d[.,](?:00|30)$")
BEFORE_SHT_RE = re.compile(r"^\s*шт\.?(?![а-яА-ЯёЁ])", re.IGNORECASE)
UNIT_PRICE_RIGHT_RE = re.compile(
    r"^\s*(?:за\s+(?:шт|штук|кв|м2|м²|метр|кг|шприц|час|урок|день|мес|чел)|/(?:кг|шт|м2|час|мес))",
    re.IGNORECASE,
)
TECH_CTX_RE = re.compile(
    r"(gtx|rtx|rx\s*\d|ryzen|intel|core|ddr|ssd|hdd|gb|гб|tb|тб|оператив|проц|видеокарт|айфон|iphone|samsung|redmi|xiaomi|poco|ps4|ps5|xbox)",
    re.IGNORECASE,
)
REALTY_RENT_RE = re.compile(r"(аренд|снять|сдать|сниму|посуточн|долгосрочн|длительн|квартплат|коммунал|счетчик|счётчик|залог)", re.IGNORECASE)
SERVICE_WORK_RE = re.compile(r"(ремонт|уборк|клининг|замер|выезд|стрижк|маникюр|мастер|доставк|перевез|установ|монтаж|покле|покрас|чистк|дизайн|диагностик|консультац)", re.IGNORECASE)


def mask_noise(text):
    clean = TAG_RE.sub(lambda m: " " * len(m.group(0)), text)
    return UNICODE_ESC_RE.sub(lambda m: " " * len(m.group(0)), clean)


def strip_noise(text):
    clean = TAG_RE.sub(" ", text)
    return UNICODE_ESC_RE.sub(" ", clean)


def norm_numbers(s):
    return re.sub(r"\d+", "NUM", s)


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
        if re.fullmatch(r"\d+", span) and BEFORE_SHT_RE.match(clean[end:end + 8]):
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

        chat_texts.append(f"VERT_{v} B: {norm_numbers(buyer_all[:1400])} S: {norm_numbers(seller_all[:700])}")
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
        span_counts, val_has_unit = {}, {}
        for c in chat_cands:
            sp, vv = c[3], c[6]
            span_counts[sp] = span_counts.get(sp, 0) + 1
            if bool(re.search(UNIT_MAG, sp, re.IGNORECASE)) or bool(re.search(UNIT_CUR, sp, re.IGNORECASE)):
                val_has_unit[round(vv, 2)] = True
        is_buyout_chat = int(bool(BUYOUT_RE.search(buyer_all)) or bool(re.search(r"выкуп|ломбард|скупк", seller_all, re.IGNORECASE)))
        is_bargain_chat = int(bool(BARGAIN_CTX_RE.search(buyer_all)))
        has_tech_chat = int(bool(TECH_CTX_RE.search(buyer_all)))
        is_rent_chat = int(bool(REALTY_RENT_RE.search(buyer_all + " " + seller_all)))
        is_service_work_chat = int(bool(SERVICE_WORK_RE.search(buyer_all)))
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

            masked_msg = re.sub(r"\s+", " ", norm_numbers((clean_txt[:start] + " TARGETPRICE " + clean_txt[end:]).strip()))
            prev_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[m_idx - 1].get("text", "")))) if m_idx > 0 else ""
            prev_side = "SELLER" if (m_idx > 0 and msgs[m_idx - 1]["side"]) else "BUYER"
            next_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[m_idx + 1].get("text", "")))) if m_idx + 1 < total_msgs else ""
            next_side = "SELLER" if (m_idx + 1 < total_msgs and msgs[m_idx + 1]["side"]) else "BUYER"

            prev_s_msg = ""
            for k in range(m_idx - 1, -1, -1):
                if msgs[k]["side"] is True:
                    prev_s_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[k].get("text", ""))))
                    break
            next_s_msg = ""
            for k in range(m_idx + 1, total_msgs):
                if msgs[k]["side"] is True:
                    next_s_msg = re.sub(r"\s+", " ", strip_noise(str(msgs[k].get("text", ""))))
                    break

            next_s_vals = [parse_price_value(sp) for sp, _, _ in extract_candidates(next_s_msg)] if next_s_msg else []
            next_s_has_price = int(len(next_s_vals) > 0)
            next_s_max = max(next_s_vals) if next_s_vals else 0.0
            next_s_higher = int(next_s_max > val and val > 0)
            next_s_bargain = int(bool(SELLER_BARGAIN_REPLY_RE.search(next_s_msg)))
            prev_s_vals = [parse_price_value(sp) for sp, _, _ in extract_candidates(prev_s_msg)] if prev_s_msg else []
            prev_s_max = max(prev_s_vals) if prev_s_vals else 0.0
            ratio_prev_s = val / (prev_s_max + 1e-5) if prev_s_max > 0 else -1.0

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
            is_time_cd = int(bool(TIME_COMMA_DOT_RE.fullmatch(span)) and (":" in left_ctx[-15:] or bool(re.search(r"(до|с|со|в|к)\s*$", left_ctx, re.I))))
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
            has_exact_dup_later = int(any(c[3] == span for c in chat_cands[c_order + 1:]))

            ctx_text = (
                f"VERT_{v} SHAPE_{span_shape} {l_tok} {r_tok} {lv_tok} {rv_tok} "
                f"{masked_msg[:280]} __PS__ {norm_numbers(prev_s_msg[:120])} __NS__ {norm_numbers(next_s_msg[:100])} "
                f"__P_{prev_side}__ {norm_numbers(prev_msg[:100])} __N_{next_side}__ {norm_numbers(next_msg[:100])}"
            )
            local_ctx = f"{v} {left_ctx[-35:]} TARGETPRICE {right_ctx[:35]}"

            num_feats = [
                np.log1p(max(val, 0.0)), np.log1p(max(max_val, 0.0)), np.log1p(max(min_val, 0.0)),
                val / (max_val + 1e-5), val_rank, int(val == max_val), int(val == min_val),
                has_later_higher, other_same_val_has_unit, has_exact_dup_later,
                len(chat_cands), unique_spans, span_counts[span], val_count_in_chat, msg_cand_cnt,
                c_order, c_order / max(len(chat_cands) - 1, 1), int(c_order == 0), int(c_order == len(chat_cands) - 1),
                m_idx, m_idx / max(total_msgs - 1, 1), b_order / max(len(buyer_msgs) - 1, 1),
                int(b_order == 0), int(b_order == len(buyer_msgs) - 1),
                total_msgs, len(buyer_msgs), len(seller_msgs),
                start / max(len(text), 1), end / max(len(text), 1), np.log1p(len(text)),
                len(span), num_digits, int(is_digits), int(has_space), int(has_dot), int(has_comma), int(has_apos),
                ends_dot, int(has_mag), int(has_cur), int(is_word_only), int(is_year), int(is_vaz), is_date, is_time_cd,
                int(is_long_code), int(is_leading_zero), int(ends_00), int(ends_000),
                int(val < 10), int(10 <= val < 100), int(100 <= val < 1000), int(1000 <= val < 100000), int(val >= 100000),
                int(is_only_span), int(is_questionnaire), all_has_q, int(is_voice), is_time,
                is_range_left, is_range_right, is_attached_left_letter, is_attached_right_letter,
                is_buyout_chat, is_bargain_chat, has_tech_chat, is_rent_chat, is_service_work_chat,
                seller_has_digit, np.log1p(max(seller_max, 0.0)), np.log1p(max(seller_min, 0.0)),
                ratio_seller_max, ratio_seller_min, ratio_prev_s,
                int(span in seller_spans), next_s_has_price, next_s_higher, next_s_bargain,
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
                int(v == "Realty" and is_rent_chat),
                int(v == "Transport" and (30 <= val <= 15000 or 30000 <= val <= 20000000)),
                int(v == "Realty" and (1 <= val <= 100 or 10000 <= val <= 100000000)),
            ]
            rows.append({
                "chat_idx": chat_idx, "msg_idx": m_idx, "chat_id": row["chat_id"], "vertical": v,
                "span": span, "val": val, "ctx_text": ctx_text, "local_ctx": local_ctx,
                "num_feats": num_feats, "label": int(span == target) if is_train else 0,
                "chat_has_pos": int(target != "NONE") if is_train else 0,
            })
    chat_df = pd.DataFrame({
        "chat_idx": df.index.values, "chat_id": chat_ids,
        "chat_text": chat_texts, "chat_label": chat_labels,
    })
    return pd.DataFrame(rows), chat_df


def make_stage2(cands_df, num_mat, chat_p, chat_svc, chat_cnb, p_lr, p_sgd, p_loc, p_svc, p_rc, p_cnb, p_cond):
    chat_idx = cands_df["chat_idx"].values
    cp = chat_p[chat_idx]
    cs = chat_svc[chat_idx]
    cb = chat_cnb[chat_idx]
    df = pd.DataFrame({
        "chat_idx": chat_idx, "msg_idx": cands_df["msg_idx"].values, "val": cands_df["val"].values,
        "p_lr": p_lr, "p_sgd": p_sgd, "p_loc": p_loc, "p_svc": p_svc, "p_rc": p_rc, "p_cnb": p_cnb, "p_cond": p_cond,
    })
    df["p_mean"] = 0.35 * p_lr + 0.25 * p_sgd + 0.20 * (1.0 / (1.0 + np.exp(-np.clip(p_svc, -20, 20)))) + 0.20 * p_cond
    g = df.groupby("chat_idx")
    max_lr = g["p_lr"].transform("max")
    sum_lr = g["p_lr"].transform("sum")
    mean_lr = g["p_lr"].transform("mean")
    std_lr = g["p_lr"].transform("std").fillna(0.0)
    max_mean = g["p_mean"].transform("max")
    sum_mean = g["p_mean"].transform("sum")
    max_sgd = g["p_sgd"].transform("max")
    max_loc = g["p_loc"].transform("max")
    max_svc = g["p_svc"].transform("max")
    max_rc = g["p_rc"].transform("max")
    max_cnb = g["p_cnb"].transform("max")
    max_cond = g["p_cond"].transform("max")
    rank_lr = g["p_lr"].rank(ascending=False, method="first")
    rank_mean = g["p_mean"].rank(ascending=False, method="first")
    df["non1_lr"] = np.where(rank_lr == 1, -1.0, df["p_lr"])
    sec_lr = df.groupby("chat_idx")["non1_lr"].transform("max").clip(lower=0.0)
    df["non1_mean"] = np.where(rank_mean == 1, -1.0, df["p_mean"])
    sec_mean = df.groupby("chat_idx")["non1_mean"].transform("max").clip(lower=0.0)
    msg_max_p = df.groupby(["chat_idx", "msg_idx"])["p_mean"].transform("max")
    cnt_gt3 = df.assign(f=(df["p_lr"] >= 0.3).astype(np.float32)).groupby("chat_idx")["f"].transform("sum")
    cnt_gt5 = df.assign(f=(df["p_lr"] >= 0.5).astype(np.float32)).groupby("chat_idx")["f"].transform("sum")
    plaus_feats = []
    for thr in [0.15, 0.30, 0.45]:
        df["pv"] = np.where(df["p_mean"] >= thr, df["val"], -1.0)
        mpv = df.groupby("chat_idx")["pv"].transform("max")
        plaus_feats.append(((df["p_mean"] >= thr) & (df["val"] == mpv)).astype(np.float32).values)
        plaus_feats.append(np.log1p((mpv - df["val"]).clip(lower=0.0)).values)
    df["cv"] = np.where(df["p_cond"] >= 0.35, df["val"], -1.0)
    is_mc = ((df["p_cond"] >= 0.35) & (df["val"] == df.groupby("chat_idx")["cv"].transform("max"))).astype(np.float32).values
    extra = np.column_stack([
        p_lr, p_sgd, p_loc, p_svc, p_rc, p_cnb, p_cond, df["p_mean"].values,
        cp, cs, cb,
        max_lr.values, sum_lr.values, mean_lr.values, std_lr.values,
        max_mean.values, sum_mean.values,
        (p_lr - max_lr.values), (p_lr / (sum_lr.values + 1e-5)), (p_lr - sec_lr.values), rank_lr.values,
        (df["p_mean"].values - max_mean.values), (df["p_mean"].values - sec_mean.values), rank_mean.values,
        (p_sgd - max_sgd.values), (p_loc - max_loc.values), (p_svc - max_svc.values),
        (p_rc - max_rc.values), (p_cnb - max_cnb.values), (p_cond - max_cond.values),
        (df["p_mean"].values - msg_max_p.values), (df["p_mean"].values == msg_max_p.values).astype(np.float32),
        cnt_gt3.values, cnt_gt5.values, is_mc,
        (p_lr * cp), (df["p_mean"].values * cp), (p_cond * cp),
        *plaus_feats,
    ]).astype(np.float32)
    return np.hstack([num_mat, extra])


def pick_best_rows(cands_df, probs, delta=0.0):
    tmp = cands_df[["chat_idx", "span", "val"]].copy()
    tmp["prob"] = probs
    if delta <= 0.0:
        return tmp.loc[tmp.groupby("chat_idx")["prob"].idxmax()].set_index("chat_idx")
    max_p = tmp.groupby("chat_idx")["prob"].transform("max")
    keep = tmp[tmp["prob"] >= np.maximum(max_p - delta, 0.35)].copy()
    keep = keep.sort_values(["chat_idx", "val", "prob"], ascending=[True, False, False])
    return keep.groupby("chat_idx").first()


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


def eval_probs(tv_df, cands_df, probs, delta=0.0):
    best_df = pick_best_rows(cands_df, probs, delta=delta)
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

vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=70000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[?₽$€]")
vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=45000, sublinear_tf=True)
v_chat = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
scaler = StandardScaler()

X_tv_w = vw.fit_transform(tv_cands["ctx_text"])
X_te_w = vw.transform(te_cands["ctx_text"])
X_tv_c = vc.fit_transform(tv_cands["local_ctx"])
X_te_c = vc.transform(te_cands["local_ctx"])
X_tv_txt = hstack([X_tv_w, X_tv_c]).tocsr()
X_te_txt = hstack([X_te_w, X_te_c]).tocsr()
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

oof_lr = np.zeros(len(tv_cands), np.float32)
te_lr = np.zeros(len(te_cands), np.float32)
oof_sgd = np.zeros(len(tv_cands), np.float32)
te_sgd = np.zeros(len(te_cands), np.float32)
oof_loc = np.zeros(len(tv_cands), np.float32)
te_loc = np.zeros(len(te_cands), np.float32)
oof_svc = np.zeros(len(tv_cands), np.float32)
te_svc = np.zeros(len(te_cands), np.float32)
oof_rc = np.zeros(len(tv_cands), np.float32)
te_rc = np.zeros(len(te_cands), np.float32)
oof_cnb = np.zeros(len(tv_cands), np.float32)
te_cnb = np.zeros(len(te_cands), np.float32)
oof_cond = np.zeros(len(tv_cands), np.float32)
te_cond = np.zeros(len(te_cands), np.float32)
fold_ids = np.zeros(len(tv_cands), np.int32)

print("Этап 1: обучаю 7 текстовых моделей на 5 фолдах (4-5 минут)...")
for fold, (tr_i, va_i) in enumerate(gkf.split(X_tv_all, y_tv, groups_tv)):
    print(f"  Этап 1, фолд {fold + 1}/5...")
    fold_ids[va_i] = fold

    m = LogisticRegression(C=2.0, solver="lbfgs", tol=1e-3, max_iter=300)
    m.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_lr[va_i] = m.predict_proba(X_tv_all[va_i])[:, 1]
    te_lr += m.predict_proba(X_te_all)[:, 1] / 5.0

    m = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=300, tol=1e-4, random_state=42 + fold)
    m.fit(X_tv_txt[tr_i], y_tv[tr_i])
    oof_sgd[va_i] = m.predict_proba(X_tv_txt[va_i])[:, 1]
    te_sgd += m.predict_proba(X_te_txt)[:, 1] / 5.0

    m = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=300, tol=1e-4, random_state=42 + fold)
    m.fit(X_tv_c[tr_i], y_tv[tr_i])
    oof_loc[va_i] = m.predict_proba(X_tv_c[va_i])[:, 1]
    te_loc += m.predict_proba(X_te_c)[:, 1] / 5.0

    m = LinearSVC(C=0.4, max_iter=2000, dual="auto", random_state=42 + fold)
    m.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_svc[va_i] = m.decision_function(X_tv_all[va_i])
    te_svc += m.decision_function(X_te_all) / 5.0

    m = RidgeClassifier(alpha=2.5, solver="lsqr", tol=1e-3)
    m.fit(X_tv_all[tr_i], y_tv[tr_i])
    oof_rc[va_i] = m.decision_function(X_tv_all[va_i])
    te_rc += m.decision_function(X_te_all) / 5.0

    m = ComplementNB(alpha=0.5)
    m.fit(X_tv_txt[tr_i], y_tv[tr_i])
    oof_cnb[va_i] = m.predict_proba(X_tv_txt[va_i])[:, 1]
    te_cnb += m.predict_proba(X_te_txt)[:, 1] / 5.0

    tr_pos = tr_i[pos_mask[tr_i]]
    m = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=300, tol=1e-4, random_state=100 + fold)
    m.fit(X_tv_all[tr_pos], y_tv[tr_pos])
    oof_cond[va_i] = m.predict_proba(X_tv_all[va_i])[:, 1]
    te_cond += m.predict_proba(X_te_all)[:, 1] / 5.0

chat_fold_map = dict(zip(tv_cands["chat_id"].values, fold_ids))
tv_chat_folds = np.array([chat_fold_map.get(cid, i % 5) for i, cid in enumerate(tv_chats["chat_id"].values)])
y_chat = tv_chats["chat_label"].values

oof_cp = np.zeros(len(tv_chats), np.float32)
te_cp = np.zeros(len(te_chats), np.float32)
oof_cs = np.zeros(len(tv_chats), np.float32)
te_cs = np.zeros(len(te_chats), np.float32)
oof_cb = np.zeros(len(tv_chats), np.float32)
te_cb = np.zeros(len(te_chats), np.float32)

print("Обучаю 3 модели уровня чата...")
for fold in range(5):
    tr_i = np.where(tv_chat_folds != fold)[0]
    va_i = np.where(tv_chat_folds == fold)[0]
    m = SGDClassifier(loss="log_loss", alpha=2e-5, max_iter=300, tol=1e-4, random_state=42 + fold)
    m.fit(X_tv_chat[tr_i], y_chat[tr_i])
    oof_cp[va_i] = m.predict_proba(X_tv_chat[va_i])[:, 1]
    te_cp += m.predict_proba(X_te_chat)[:, 1] / 5.0

    m = LinearSVC(C=0.4, max_iter=2000, dual="auto", random_state=42 + fold)
    m.fit(X_tv_chat[tr_i], y_chat[tr_i])
    oof_cs[va_i] = m.decision_function(X_tv_chat[va_i])
    te_cs += m.decision_function(X_te_chat) / 5.0

    m = ComplementNB(alpha=0.5)
    m.fit(X_tv_chat[tr_i], y_chat[tr_i])
    oof_cb[va_i] = m.predict_proba(X_tv_chat[va_i])[:, 1]
    te_cb += m.predict_proba(X_te_chat)[:, 1] / 5.0

X2_tv = make_stage2(tv_cands, X_tv_num, oof_cp, oof_cs, oof_cb, oof_lr, oof_sgd, oof_loc, oof_svc, oof_rc, oof_cnb, oof_cond)
X2_te = make_stage2(te_cands, X_te_num, te_cp, te_cs, te_cb, te_lr, te_sgd, te_loc, te_svc, te_rc, te_cnb, te_cond)

w_map = {"Goods": 1.0, "Transport": 1.0, "Realty": 1.4, "Services": 2.0}
sw = tv_cands["vertical"].map(w_map).values.astype(np.float32)

oof_hgb1 = np.zeros(len(tv_cands), np.float32)
te_hgb1 = np.zeros(len(te_cands), np.float32)
oof_hgb2 = np.zeros(len(tv_cands), np.float32)
te_hgb2 = np.zeros(len(te_cands), np.float32)
oof_hgbw = np.zeros(len(tv_cands), np.float32)
te_hgbw = np.zeros(len(te_cands), np.float32)
oof_et = np.zeros(len(tv_cands), np.float32)
te_et = np.zeros(len(te_cands), np.float32)
oof_rf = np.zeros(len(tv_cands), np.float32)
te_rf = np.zeros(len(te_cands), np.float32)

print("Этап 2: обучаю ансамбль из 5 моделей (HGB31, HGB15, HGBw, ET, RF)...")
for fold in range(5):
    print(f"  Этап 2, фолд {fold + 1}/5...")
    tr_i = np.where(fold_ids != fold)[0]
    va_i = np.where(fold_ids == fold)[0]

    m = HistGradientBoostingClassifier(max_iter=450, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=3.0, early_stopping=True, validation_fraction=0.1, random_state=42 + fold)
    m.fit(X2_tv[tr_i], y_tv[tr_i])
    oof_hgb1[va_i] = m.predict_proba(X2_tv[va_i])[:, 1]
    te_hgb1 += m.predict_proba(X2_te)[:, 1] / 5.0

    m = HistGradientBoostingClassifier(max_iter=450, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=35, l2_regularization=5.0, early_stopping=True, validation_fraction=0.1, random_state=142 + fold)
    m.fit(X2_tv[tr_i], y_tv[tr_i])
    oof_hgb2[va_i] = m.predict_proba(X2_tv[va_i])[:, 1]
    te_hgb2 += m.predict_proba(X2_te)[:, 1] / 5.0

    m = HistGradientBoostingClassifier(max_iter=450, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=25, l2_regularization=4.0, early_stopping=True, validation_fraction=0.1, random_state=242 + fold)
    m.fit(X2_tv[tr_i], y_tv[tr_i], sample_weight=sw[tr_i])
    oof_hgbw[va_i] = m.predict_proba(X2_tv[va_i])[:, 1]
    te_hgbw += m.predict_proba(X2_te)[:, 1] / 5.0

    m = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42 + fold)
    m.fit(X2_tv[tr_i], y_tv[tr_i])
    oof_et[va_i] = m.predict_proba(X2_tv[va_i])[:, 1]
    te_et += m.predict_proba(X2_te)[:, 1] / 5.0

    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42 + fold)
    m.fit(X2_tv[tr_i], y_tv[tr_i])
    oof_rf[va_i] = m.predict_proba(X2_tv[va_i])[:, 1]
    te_rf += m.predict_proba(X2_te)[:, 1] / 5.0

oof_hgb_avg = (oof_hgb1 + oof_hgb2 + oof_hgbw) / 3.0
te_hgb_avg = (te_hgb1 + te_hgb2 + te_hgbw) / 3.0

options = [
    ("LogReg", oof_lr, te_lr),
    ("HGB31", oof_hgb1, te_hgb1),
    ("HGB15", oof_hgb2, te_hgb2),
    ("HGBw", oof_hgbw, te_hgbw),
    ("ET", oof_et, te_et),
    ("RF", oof_rf, te_rf),
    ("HGB_avg", oof_hgb_avg, te_hgb_avg),
    ("Blend 0.5H+0.25E+0.25R", 0.50 * oof_hgb_avg + 0.25 * oof_et + 0.25 * oof_rf, 0.50 * te_hgb_avg + 0.25 * te_et + 0.25 * te_rf),
    ("Blend 0.4H+0.4E+0.2R", 0.40 * oof_hgb_avg + 0.40 * oof_et + 0.20 * oof_rf, 0.40 * te_hgb_avg + 0.40 * te_et + 0.20 * te_rf),
    ("Blend 0.35H+0.45E+0.2R", 0.35 * oof_hgb_avg + 0.45 * oof_et + 0.20 * oof_rf, 0.35 * te_hgb_avg + 0.45 * te_et + 0.20 * te_rf),
]

best_result = None
print("\nСравнение на OOF (train+val):")
for name, oof_p, te_p in options:
    m, by_v, th = eval_probs(tv, tv_cands, oof_p, delta=0.0)
    parts = ", ".join(f"{k}={v:.4f}" for k, v in by_v.items())
    print(f"  {name:24s}: {m:.4f} | {parts}")
    if best_result is None or m > best_result[0]:
        best_result = (m, name, by_v, th, oof_p, te_p, 0.0)

win_oof = best_result[4]
win_te = best_result[5]
print("\nПроверка правила максимума цены:")
for d in [0.0, 0.04, 0.08, 0.12]:
    m, by_v, th = eval_probs(tv, tv_cands, win_oof, delta=d)
    print(f"  delta={d:.2f}: {m:.4f}")
    if m > best_result[0]:
        best_result = (m, best_result[1], by_v, th, win_oof, win_te, d)

best_m, best_name, best_by_v, best_th, _, best_te_p, best_delta = best_result
print(f"\nВыбрано: {best_name} (delta={best_delta:.2f}) | OOF Macro-F1: {best_m:.4f}")
print(f"Пороги: {best_th}")

best_te = pick_best_rows(te_cands, best_te_p, delta=best_delta)
test_preds = predict_with_thresholds(test, best_te, best_th)

submission = pd.DataFrame({
    "chat_id": test["chat_id"],
    "target_price": test_preds,
})
submission.to_csv("answer_v4.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

check = pd.read_csv("answer_v4.csv", dtype=str, keep_default_na=False)
assert list(check.columns) == ["chat_id", "target_price"]
assert len(check) == len(test)
assert check["chat_id"].nunique() == len(test)
assert set(check["chat_id"]) == set(test["chat_id"])
assert (check["target_price"].str.strip() == "").sum() == 0
assert (check["target_price"].str.contains(r"[\r\n]", regex=True)).sum() == 0

print("\nФайл answer_v4.csv готов! Строк:", len(check))
test_check = test[["vertical"]].copy()
test_check["pred"] = test_preds
for v in VERTICALS:
    tr_n = (tv.loc[tv["vertical"] == v, "target"] == "NONE").mean()
    te_n = (test_check.loc[test_check["vertical"] == v, "pred"] == "NONE").mean()
    cnt = (test_check.loc[test_check["vertical"] == v, "pred"] != "NONE").sum()
    print(f"  {v:10s}: train+val_NONE={tr_n:.1%} | test_pred_NONE={te_n:.1%} ({cnt} с ценой)")
