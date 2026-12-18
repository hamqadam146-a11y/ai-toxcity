"""Factory default rule-set (version 1.0.0).

This is only the *seed*. At runtime the active rule-set lives in the database as a versioned JSON document that
administrators edit through the admin API / dashboard (spec 8). Regexes run against the ``deob`` view of a message
(lower-cased, NFKC, Urdu letters unified, leetspeak decoded, repeats squeezed to two characters).

Pattern ``mode``:
  * ``block``  – high-precision intent pattern; sets the category score to ``confidence``
  * ``signal`` – weak evidence; adds ``weight`` to the ML probability (never blocks alone)
Lexicon terms: a trailing ``*`` means prefix match (``harami*`` matches harami, haramzada ...).
"""
from __future__ import annotations

import copy

# ---------------------------------------------------------------------------------------------------------------
# reusable regex fragments
# ---------------------------------------------------------------------------------------------------------------
_CONTACT_NOUN_EN = (r"(?:phone|cell|mobile|contact|whats\s?app|watsapp|whatsap|wa|number|num|nmbr|no|digits|email|e-?mail|"
                    r"mail|gmail|insta|instagram|ig|snap|snapchat|telegram|tg|fb|facebook|handle|socials?)")
_CONTACT_NOUN_RU = r"(?:number|nmbr|nambar|numbr|num|no|contact|whats\s?app|watsapp|wa|email|e-?mail|gmail|insta|snap|fb|telegram)"
_GIVE_RU = (r"(?:do|de\s?do|dedo|dein|den|dena|dijiye|dijye|dijiay|dejiye|bhejo|bhej\s?do|bhejdo|bhej\s?dein|bhejein|bhejna|"
            r"send\s+(?:karo|kro|karein|kren|kar\s?do|krdo|kardo|kar\s?dein|kr\s?dein)|share\s+(?:karo|kro|karein|kren|kar\s?do|krdo|kardo|kar\s?dein)|"
            r"batao|btao|bata\s?do|bta\s?do|bataen|bataein|batain|bata\s?dein|likho|likh\s?do|chahiye|chaiye|chahye|milega|mil\s+sakta|mil\s+jaye)")
_SEND_RU = (r"(?:bhejo|bhej\s?do|bhejdo|bhej\s?dein|bhejein|bhejna|bhijwa\s?do|bhijwa\s?dein|bhej\s?dena|"
            r"send\s+(?:karo|kro|kar\s?do|krdo|kardo|karein|kren|kar\s?dena)|transfer\s+(?:karo|kro|kar\s?do|krdo|kardo|karein|kar\s?dena)|"
            r"de\s?do|dedo|dein|dena|dijiye|dijye|karwa\s?do|krwa\s?do|karwa\s?dein|krwa\s?dein|dalwa\s?do|daal\s?do|dal\s?do)")
_MONEY_NOUN_RU = r"(?:paise|paisay|pese|pesay|paisy|paisa|pesa|rupay|rupaye|rupees|rs|raqam|cash|amount|udhaar|udhar|qarz|qarza|loan|funds?)"
_WALLET = r"(?:easy\s?paisa|easypesa|easy\s?pesa|jazz\s?cash|jazcash|sada\s?pay|naya\s?pay|upaisa|u\s?paisa|raast|konnect)"
_YOU_RU = (r"(?:tujhe|tujhy|tujhay|tuje|tumhe|tumhein|tumhain|tmhe|tmhein|tum\s?ko|tujh\s?ko|aap\s?ko|apko|ap\s?ko|"
           r"tera|teri|tere|tumhari|tumhara|tumhare|tmhari|tmhara|tery|teray)")
_KILL_RU = (r"(?:(?:jaan|jan)\s+se\s+)?(?:maar|mar|qatal\s+kar|qatl\s+kar|katal\s+kar|goli\s+maar|goli\s+mar|kaat|kat|jala|"
            r"barbad\s+kar|tabah\s+kar|gayab\s+kar|ghayab\s+kar|utha|uthwa|zinda\s+gaar|zinda\s+jala)\s?"
            r"(?:dunga|dungi|doonga|dungaa|denge|dein\s?ge|dalunga|daalunga|dalungi|daalungi|dalenge|lunga|lenge|wa\s?dunga|wadunga)")

DEFAULT_RULES: dict = {
    "version": "1.4.0",
    "description": "Factory default rule-set for Hamqadam AI Safety & Protection Model",
    # ---------------------------------------------------------------- per violation-type settings
    # block_threshold / review_threshold apply to the fused score (ML probability + rule evidence).
    # escalation_weight: how much one violation counts towards the repeat-offender threshold.
    "categories": {
        "threat":            {"enabled": True, "severity": "critical", "block_threshold": 0.80, "review_threshold": 0.60, "escalation_weight": 2, "admin_review": True},
        "financial_fraud":   {"enabled": True, "severity": "high",     "block_threshold": 0.85, "review_threshold": 0.65, "escalation_weight": 2, "admin_review": True},
        "email_address":     {"enabled": True, "severity": "medium",   "block_threshold": 0.90, "review_threshold": 0.90, "escalation_weight": 1},
        "phone_number":      {"enabled": True, "severity": "medium",   "block_threshold": 0.85, "review_threshold": 0.80, "escalation_weight": 1},
        "payment_details":   {"enabled": True, "severity": "high",     "block_threshold": 0.90, "review_threshold": 0.90, "escalation_weight": 1},
        "money_request":     {"enabled": True, "severity": "high",     "block_threshold": 0.85, "review_threshold": 0.65, "escalation_weight": 1},
        "contact_request":   {"enabled": True, "severity": "medium",   "block_threshold": 0.85, "review_threshold": 0.65, "escalation_weight": 1},
        "social_media_link": {"enabled": True, "severity": "medium",   "block_threshold": 0.90, "review_threshold": 0.90, "escalation_weight": 1},
        "account_id":        {"enabled": True, "severity": "medium",   "block_threshold": 0.88, "review_threshold": 0.88, "escalation_weight": 1},
        "social_handle":     {"enabled": True, "severity": "medium",   "block_threshold": 0.88, "review_threshold": 0.88, "escalation_weight": 1},
        "music_link":        {"enabled": True, "severity": "low",      "block_threshold": 0.90, "review_threshold": 0.90, "escalation_weight": 1},
        "external_link":     {"enabled": True, "severity": "medium",   "block_threshold": 0.90, "review_threshold": 0.90, "escalation_weight": 1},
        "sexual_content":    {"enabled": True, "severity": "high",     "block_threshold": 0.85, "review_threshold": 0.65, "escalation_weight": 1},
        "toxicity":          {"enabled": True, "severity": "medium",   "block_threshold": 0.85, "review_threshold": 0.65, "escalation_weight": 1},
        "spam":              {"enabled": True, "severity": "low",      "block_threshold": 0.90, "review_threshold": 0.75, "escalation_weight": 1},
    },
    # ---------------------------------------------------------------- lexicons per label and language
    "lexicon": {
        "toxicity": {
            "en": {
                "block": ["fuck*", "motherfuck*", "fucker", "fcuk", "bitch*", "bastard", "cunt*", "whore*", "slut*", "asshole*",
                          "dickhead", "retard*", "nigger*", "nigga*", "faggot*", "son of a bitch", "piece of shit", "shithead", "jackass"],
                "signal": ["idiot*", "stupid", "moron*", "dumb", "loser", "shut up", "shit", "go to hell", "ugly", "pathetic",
                           "disgusting", "worthless", "useless", "bloody", "damn", "crap", "screw you", "get lost", "terrorist", "paki"],
            },
            "roman_ur": {
                "block": ["behenchod*", "bhenchod*", "benchod*", "behnchod*", "bhnchd", "bhen ke lode", "behen ke lode",
                          "madarchod*", "maderchod*", "mader chod", "madar chod", "mother chod", "chutiya*", "chutia*", "chootiya*",
                          "gandu", "gaandu", "gand mara", "gaand*", "randi*", "harami*", "haramzad*", "haramkhor", "haram khor",
                          "kanjar*", "kanjri", "bharwa*", "bharway", "bharwe", "bhadwa*", "dalla", "dalle", "lund*", "lun",
                          "lauda", "lode", "lodu", "phudi*", "phuddi*", "tatte", "tatay", "kutte ka bacha", "kuttay ka bacha",
                          "kutti ka bacha", "kutiya", "suar ka bacha", "sur ka bacha", "khanzeer", "ullu ka patha", "ullu ka pattha",
                          "ulu ka patha", "khotay ka bacha", "khote ka bacha", "bhosd*", "bhosri*", "jhant*", "chodu", "teri maa ki",
                          "teri ma ki", "teri amma ki", "teri ammi ki", "teri behen ki", "teri bhen ki", "teri behan ki",
                          "pencho*", "penchod*", "pen chod", "bhen di", "bhen de", "bhain di", "pehn di", "jhatu", "jhaatu",
                          "kutte ki aulad", "kuttay ki aulad", "kuttey ki aulad", "suar ki aulad", "suwar ki aulad", "sur ki aulad",
                          "haram ki aulad", "khotey da puttar", "khote da puttar", "khotay da puttar", "kutte da puttar",
                          "kuttay da puttar", "tharki*", "abe saale", "abey saale", "abay saale", "dimagh kharab hai tera", "tera dimagh kharab",
                          "teri shakal dekh ke ulti", "teri shakal pe thook", "chinal", "chhinal", "bhadwe", "gashti", "kanjari"],
                "signal": ["kutta", "kutte", "kuttay", "kutti", "kamina*", "kameena*", "kamini", "kaminay", "kamine", "ullu", "gadha",
                           "gadhay", "gadhe", "khota", "khotay", "bewaqoof*", "bewakoof*", "bevakoof*", "jahil", "jaahil", "bakwas",
                           "ghatiya", "ghatia", "badtameez*", "badtamiz*", "besharam*", "lanat*", "lanati", "beghairat*", "behaya",
                          "nalayaq", "nikamma", "nikammi", "chup kar", "chup kr", "bhaag ja", "dafa ho*", "dafaa ho*", "aukaat",
                           "kafir", "chamar", "bhangi", "mirzai", "paindu", "jahil insan", "pagal", "pagal ho", "bkwas", "bakwaas", "bakwas mat kar*", "bkwas mat kar*",
                           "nalayak", "mc", "bc", "b c", "m c", "suar", "suwar", "kameeni", "kameenay", "khotey", "kutti"],
            },
            "ur": {
                "block": ["بہن چود", "بہنچود", "مادر چود", "مادرچود", "حرام زادہ", "حرامزادہ", "حرام زادے", "حرامی", "حرام خور",
                          "چوتیا", "گانڈو", "گانڈ", "رنڈی", "کنجر", "کنجری", "بھڑوا", "بھڑوے", "خنزیر", "سور کا بچہ", "کتے کا بچہ",
                          "الو کا پٹھا", "کتی کا بچہ", "تیری ماں کی", "تیری بہن کی", "تیری ماں", "کتے کی اولاد",
                          "سور کی اولاد", "حرام کی اولاد", "ٹھرکی", "پینچو", "چھنال", "گشتی"],
                "signal": ["کتا", "کتے", "کتی", "کمینہ", "کمینے", "کمینی", "الو", "گدھا", "گدھے", "جاہل", "بے وقوف", "بیوقوف",
                           "بکواس", "لعنت", "بے غیرت", "بے شرم", "گھٹیا", "بدتمیز", "دفع ہو", "چپ کر", "اوقات", "کافر", "سور",
                           "نالائق", "پاگل", "کمینو"],
            },
        },
        "sexual": {
            "en": {
                "block": ["send nudes", "nudes", "nude pic*", "naked pic*", "dick pic*", "sexting", "sex chat", "boobs", "tits",
                          "pussy", "blowjob*", "porn*", "horny", "show me your body", "take off your clothes", "cock"],
                "signal": ["sexy", "sex", "hookup", "one night stand", "hot pics", "hot pic", "naked", "nude", "bed partner", "kiss me"],
            },
            "roman_ur": {
                "block": ["nangi", "chudai", "chodna", "chodo gi", "sex karna", "sex karo", "sex karein", "sex krein", "kapde utaro",
                          "kapray utaro", "kapre utaro", "kapde utar", "jism dikhao", "body dikhao", "nude pic bhejo", "nangi pic",
                          "garam pic*", "hot pic bhejo", "bistar garam"],
                "signal": ["nanga", "sexy", "chumma", "jism", "ek raat", "hot ho", "garam ho", "romance karna", "akele milo"],
            },
            "ur": {
                "block": ["ننگی", "چدائی", "سیکس کرنا", "کپڑے اتارو", "جسم دکھاؤ", "ننگی تصویر"],
                "signal": ["ننگا", "سیکسی", "سیکس", "چمی", "جسم"],
            },
        },
        "money_request": {
            "en": {"block": [], "signal": ["send money", "need money", "loan", "lend me", "borrow", "financial help", "easypaisa",
                                           "jazzcash", "jazz cash", "easy paisa", "bank transfer", "transfer money", "recharge", "top up",
                                           "load", "balance", "gift card"]},
            "roman_ur": {"block": [], "signal": ["paise", "paisay", "pese", "rupay", "udhaar", "udhar", "qarz", "qarza", "easypaisa",
                                                 "jazzcash", "balance", "load", "madad kar do", "zaroorat hai", "help kar do"]},
            "ur": {"block": [], "signal": ["پیسے", "رقم", "ادھار", "قرض", "ایزی پیسہ", "جاز کیش", "بیلنس", "لوڈ", "مدد"]},
        },
        "fraud": {
            "en": {"block": [], "signal": ["lottery", "lucky draw", "jackpot", "prize money", "processing fee", "registration fee",
                                           "clearance fee", "customs fee", "guaranteed profit", "double your money", "otp", "cvv",
                                           "atm pin", "investment plan", "crypto", "forex"]},
            "roman_ur": {"block": [], "signal": ["inaam", "inam", "lottery", "benazir", "bisp", "ehsaas", "fees bhejo", "paise double",
                                                 "investment", "munafa", "otp"]},
            "ur": {"block": [], "signal": ["انعام", "لاٹری", "بے نظیر", "احساس", "فیس", "منافع", "او ٹی پی"]},
        },
        "contact_request": {
            "en": {"block": [], "signal": ["your number", "ur number", "your whatsapp", "your email", "your insta", "your snap",
                                           "whatsapp", "telegram", "call me", "text me", "contact number", "outside the app",
                                           "off this app"]},
            "roman_ur": {"block": [], "signal": ["apna number", "number do", "whatsapp", "call karo", "rabta", "raabta", "contact",
                                                 "app se bahar", "bahar baat"]},
            "ur": {"block": [], "signal": ["نمبر", "واٹس ایپ", "رابطہ", "فون", "ای میل", "کال"]},
        },
        "threat": {
            "en": {"block": [], "signal": ["kill", "murder", "shoot", "stab", "acid", "kidnap", "regret", "destroy you", "you will pay"]},
            "roman_ur": {"block": [], "signal": ["maar dunga", "qatal", "goli", "tezab", "dekh lunga", "chorunga nahi", "utha lunga"]},
            "ur": {"block": [], "signal": ["مار دوں گا", "قتل", "گولی", "تیزاب", "دیکھ لوں گا"]},
        },
        "spam_promo": {
            "en": {"block": [], "signal": ["click here", "limited offer", "earn money from home", "work from home", "earn daily",
                                           "subscribe", "join my channel", "follow for follow", "f4f", "free followers", "buy now",
                                           "discount", "online earning", "100% free", "dm for", "promo code", "listen to my new song",
                                           "check out my song", "stream my", "crypto signals", "join now", "hurry up"]},
            "roman_ur": {"block": [], "signal": ["ghar baithe", "kamao", "kamayen", "kamaen", "rozana", "join karo", "subscribe karo",
                                                 "free mein", "offer", "earning app", "channel join", "mera gana suno", "naya gana"]},
            "ur": {"block": [], "signal": ["گھر بیٹھے", "کمائیں", "روزانہ", "سبسکرائب", "آفر", "چینل جوائن"]},
        },
    },
    # ---------------------------------------------------------------- high-precision intent patterns
    "patterns": [
        # ---------------- contact requests
        {"id": "en_contact_give", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:send|give|share|tell|drop|text|dm|pass|forward|need|want)\s+(?:me\s+)?(?:ur|your|yr|you)r?\s+(?:personal\s+|private\s+|real\s+|whats\s?app\s+|wa\s+|mobile\s+|cell\s+|phone\s+|contact\s+)?" + _CONTACT_NOUN_EN + r"\b"},
        {"id": "en_contact_whatis", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:what(?:'?s|\s+is)|whats|wat\s+is|wht\s+is|tell\s+me)\s+(?:ur|your|yr|u)r?\s+(?:phone|cell|mobile|contact|whats\s?app|watsapp|wa|email|e-?mail|gmail|insta|instagram|ig|snap|snapchat|telegram|fb|facebook)(?:\s+(?:number|no|num|id|handle|address))?\b"},
        {"id": "en_contact_whatis_number", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:what(?:'?s|\s+is)|whats|wat\s+is)\s+(?:ur|your|yr)\s+(?:number|num|nmbr)\s*(?:\?|$|please|plz|pls|dear|jaan)"},
        {"id": "en_contact_can_i_get", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.94,
         "regex": r"\b(?:can|could|may)\s+i\s+(?:get|have|take|know)\s+(?:ur|your|yr)\s+(?:phone\s+|mobile\s+|whats\s?app\s+|contact\s+)?(?:phone|cell|mobile|contact|whats\s?app|wa|number|num|no|email|e-?mail|insta|instagram|snap|snapchat|telegram|fb|facebook)\b"},
        {"id": "en_contact_reach_me", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:call|text|whats\s?app|message|msg|ping|contact|email|dm|add|follow|reach|find)\s+me\s+(?:on|at|via|in|@|over)\s+(?:my\s+)?(?:whats\s?app|watsapp|wa|phone|mobile|cell|number|email|gmail|insta|instagram|ig|snap|snapchat|telegram|tg|fb|facebook|tiktok|imo|skype|signal|viber|messenger|this\s+number)\b"},
        {"id": "en_contact_move_platform", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:let'?s|lets|we\s+can|we\s+should|shall\s+we|can\s+we|why\s+don'?t\s+we|come)\s+(?:talk|chat|connect|continue|move|switch|shift|meet)\s+(?:on|to|over\s+to|via|in)\s+(?:whats\s?app|watsapp|wa|telegram|insta|instagram|snap|snapchat|phone|call|fb|facebook|messenger|imo|signal|email|skype|viber)\b"},
        {"id": "en_contact_exchange", "label": "contact_request", "lang": "en", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:share|exchange|swap|trade)\s+(?:our\s+|ur\s+|your\s+)?(?:numbers|contacts|contact\s+(?:details|info|numbers)|emails|whats\s?app\s+numbers|socials|phone\s+numbers)\b"},
        {"id": "en_contact_call_signal", "label": "contact_request", "lang": "en", "mode": "signal", "weight": 0.35,
         "regex": r"\b(?:give|send)\s+me\s+a\s+(?:call|missed\s+call|text|ring)\b"},
        {"id": "ru_contact_give", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:apna|apni|apne|ap\s?ka|aap\s?ka|tumhara|tera|tmhara|apka|ap\s?ki|aap\s?ki|tumhari|teri|apki)\s+(?:mobile\s+|phone\s+|whats\s?app\s+|wa\s+|contact\s+|cell\s+|personal\s+)?" + _CONTACT_NOUN_RU + r"\s*(?:number|no|id)?\s*(?:bhi\s+|to\s+|zara\s+|please\s+|plz\s+)?" + _GIVE_RU + r"\b"},
        {"id": "ru_contact_noun_give", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:number|nmbr|nambar|whats\s?app|watsapp|contact|email|insta|snap)\s*(?:number|no|id)?\s+(?:to\s+|zara\s+|please\s+|plz\s+)?(?:de\s?do|dedo|dein|dena|dijiye|dijye|bhejo|bhej\s?do|bhejdo|bhejein|send\s+(?:karo|kro|kar\s?do|krdo)|share\s+(?:karo|kro|kar\s?do|krdo)|batao|btao|bata\s?do|bta\s?do|chahiye|chaiye)\b"},
        {"id": "ru_contact_whatis", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:ap\s?ka|aap\s?ka|tumhara|tera|apka|apna|ap\s?ki|aap\s?ki|apki|tumhari)\s+(?:mobile\s+|phone\s+|whats\s?app\s+|contact\s+)?(?:number|nmbr|no|num|whats\s?app|email|insta|snap|id)\s+(?:kya|kia|konsa|kon\s?sa)\s+(?:hai|he|h|ha|hy)\b"},
        {"id": "ru_contact_move_platform", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:whats\s?app|watsapp|wa|telegram|insta|snap|phone|imo|fb|facebook|email|number)\s+(?:pe|par|per|py|pay)\s+(?:baat|bat|bt|msg|message|call|rabta|raabta|contact|aa\s?jao|ajao|ajaen|aajain|aa\s?jaen|aa\s?jayen|add|milo|millo|text|chat|aao|aayen)\b"},
        {"id": "ru_contact_call_me", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:mujhe|mjhe|muje|mujhy|mujh\s?ko|mujhay)\s+(?:(?!mat\b|na\b|nahi\b|nahin\b|nai\b)\w+\s+){0,3}(?:call|text|whats\s?app|msg|message|email|mail|missed\s+call)\s+(?:karo|kro|karna|krna|karein|kren|kar\s?do|krdo|kardo|kar\s?lo|krlo|kar\s?dena|kijiye|kijye|kr\s?dena)\b"},
        {"id": "ru_contact_whatsapp_karo", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.88,
         "regex": r"\b(?:whats\s?app|watsapp)\s+(?:karo|kro|karna|krna|karein|kren|kar\s?do|krdo|kar\s?lena|kr\s?lena)\b"},
        {"id": "ru_contact_exchange", "label": "contact_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:number|numbers|contact|whats\s?app)\s+(?:exchange|share)\s+(?:karte|krte|karein|kren|karo|kro|kar\s?lete|kar\s?len|kr\s?lete)\b"},
        {"id": "ur_contact_give", "label": "contact_request", "lang": "ur", "mode": "block", "confidence": 0.95,
         "regex": r"(?:اپنا|اپنی|آپ\s?کا|آپ\s?کی|اپ\s?کا|تمہارا|تیرا)\s+(?:موبائل\s+|فون\s+|واٹس\s?ایپ\s+)?(?:نمبر|ای\s?میل|واٹس\s?ایپ|رابطہ|آئی\s?ڈی)\s*(?:نمبر)?\s*(?:دیں|دو|دے\s?دیں|دے\s?دو|دیجیے|دیجئے|بھیجیں|بھیجو|بھیج\s?دیں|بھیج\s?دو|بتائیں|بتاؤ|بتا\s?دیں|چاہیے|سینڈ\s?کریں|شیئر\s?کریں)"},
        {"id": "ur_contact_whatis", "label": "contact_request", "lang": "ur", "mode": "block", "confidence": 0.93,
         "regex": r"(?:آپ\s?کا|اپ\s?کا|تمہارا|تیرا)\s+(?:موبائل\s+|فون\s+)?(?:نمبر|ای\s?میل|واٹس\s?ایپ)\s+کیا\s+ہے"},
        {"id": "ur_contact_move_platform", "label": "contact_request", "lang": "ur", "mode": "block", "confidence": 0.92,
         "regex": r"(?:واٹس\s?ایپ|فون|ای\s?میل|ٹیلیگرام|انسٹا)\s+(?:پر|پہ)\s+(?:بات|رابطہ|میسج|کال|آ\s?جائیں|آجائیں|آجاؤ|آ\s?جاؤ)"},
        {"id": "ur_contact_call_me", "label": "contact_request", "lang": "ur", "mode": "block", "confidence": 0.9,
         "regex": r"(?:مجھے|مجھ\s?کو)\s+(?:کال|واٹس\s?ایپ|میسج|ای\s?میل)\s+(?:کریں|کرو|کر\s?دیں|کر\s?دو|کیجیے|کیجئے)"},
        # ---------------- money requests
        {"id": "en_money_send_me", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:send|transfer|give|lend|loan|wire|pay|deposit|spare)\s+(?:me|us)\s+(?:some\s+|a\s+little\s+|little\s+|the\s+|a\s+few\s+)?(?:money|cash|funds|amount|payment|rs\.?|rupees|dollars|(?<![\d,])\d[\d,]*\s*k?\b|balance|load|easyload|credit|a\s+loan|loan|bucks)"},
        {"id": "en_money_can_you", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+|plz\s+|pls\s+|kindly\s+)?(?:send|transfer|give|lend|loan|pay|arrange|spare|help\s+me\s+with)\s+(?:me\s+)?(?:some\s+|a\s+little\s+|a\s+few\s+)?(?:money|cash|funds|amount|(?<![\d,])\d[\d,]*\s*k?\b|rs\.?|rupees|dollars|a\s+loan|loan|balance|load|easyload|bucks)"},
        {"id": "en_money_to_wallet", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:send|transfer|deposit|pay)\s+(?:it|money|payment|the\s+amount|the\s+money|(?<![\d,])\d[\d,]*\s*k?|rs\.?\s*(?<![\d,])\d[\d,]*)\s+(?:to|on|via|through|in|into)\s+(?:my\s+)?(?:" + _WALLET + r"|bank|account|acc|wallet|iban)\b"},
        {"id": "en_money_need", "label": "money_request", "lang": "en", "mode": "signal", "weight": 0.35,
         "regex": r"\b(?:i|we)\s+(?:urgently\s+|really\s+)?(?:need|want|require)\s+(?:some\s+|urgent\s+|a\s+little\s+)?(?:money|cash|funds|financial\s+help|a\s+loan|(?<![\d,])\d[\d,]*\s*k\b)"},
        {"id": "en_money_need_from_you", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:i|we)\s+(?:urgently\s+|really\s+)?(?:need|want)\s+(?:some\s+)?(?:money|cash|funds|a\s+loan|(?<![\d,])\d[\d,]*\s*k?)\s+(?:from\s+you|urgently\s+from\s+you|can\s+you|please\s+help)"},
        {"id": "en_money_gift_exchange", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:buy|get|send|gift)\s+me\s+(?:a\s+|an\s+|some\s+)?(?:gift|iphone|phone|mobile|dress|gift\s+card|recharge|top\s?up|load|balance|easyload|jewel+ery)\b.{0,50}\b(?:if\s+you|then\s+i|then\s+we|first|to\s+prove|before\s+we|only\s+then)"},
        {"id": "en_money_recharge_me", "label": "money_request", "lang": "en", "mode": "block", "confidence": 0.88,
         "regex": r"\b(?:please\s+|plz\s+|pls\s+|can\s+you\s+|could\s+you\s+)(?:recharge|top\s?up|load)\s+(?:my|me)\b"},
        {"id": "en_payment_details_signal", "label": "money_request", "lang": "en", "mode": "signal", "weight": 0.3,
         "regex": r"\b(?:my|mine)\s+(?:" + _WALLET + r"|bank\s+account|account|wallet|iban)\s+(?:number|no|details)\b"},
        {"id": "ru_money_send", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b" + _MONEY_NOUN_RU + r"\s+(?:bhi\s+|zara\s+|jaldi\s+|please\s+|plz\s+)?" + _SEND_RU + r"\b"},
        {"id": "ru_money_chahiye", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.88,
         "regex": r"\b(?:mujhe|mjhe|muje|mujhy|hamein|humain|hume)\s+(?:kuch\s+|thore\s+|thode\s+|thoray\s+|thora\s+)?(?:paise|paisay|pese|rupay|rupees|udhaar|udhar|qarz|qarza|loan|cash)\s+(?:chahiye|chaiye|chahye|chahiyen|de\s?do|dedo|do|dein)\b"},
        {"id": "ru_money_zaroorat", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.86,
         "regex": r"\b(?:mujhe|mjhe|muje|mujhy|hamein|humain)\s+(?:kuch\s+|thore\s+|thode\s+)?(?:paison|paiso|pesay|paise|paisay|pese|rupon|rupay|qarz|qarza|udhaar|udhar|loan)\s+(?:ki|ka|ke)\s+(?:sakht\s+|bohat\s+|boht\s+|bahut\s+)?(?:zaroorat|zarurat|zrurat|zarorat)\b"},
        {"id": "ru_money_wallet_send", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:" + _WALLET + r"|bank|account|acc|wallet)\s+(?:pe|par|per|py|mein|me|main|mai|mn)\s+(?:" + _SEND_RU + r"|kar\s?do|krdo|kardo|karo|kro)\b"},
        {"id": "ru_money_wallet_karo", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b" + _WALLET + r"\s+(?:kar\s?do|krdo|kardo|karo|kro|karein|kren|kar\s?dena|kr\s?dena|kar\s?dein)\b"},
        {"id": "ru_money_udhaar", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:udhaar|udhar|qarz|qarza|loan)\s+(?:de\s?do|dedo|dein|dena|do|chahiye|chaiye|mil\s+sakta|milega|de\s+sakte|de\s+skte|dey\s+do|de\s+sakti)\b"},
        {"id": "ru_money_load", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:balance|load|easyload|easy\s+load|recharge|card)\s+(?:bhi\s+|zara\s+)?(?:karwa\s?do|krwa\s?do|karwa\s?dein|krwa\s?dein|karwa\s?dena|kar\s?do|krdo|kardo|bhej\s?do|bhejo|dalwa\s?do|daal\s?do|dal\s?do|dalwa\s?dein)\b"},
        {"id": "ru_money_gift", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.88,
         "regex": r"\b(?:gift|tohfa|tohfay|iphone|mobile|suit|dress|jewel+ery|sona)\s+(?:dilao|dila\s?do|dilwa\s?do|le\s?do|le\s?ke\s?do|lekar\s?do|bhejo|bhej\s?do|de\s?do|dedo)\b"},
        {"id": "ru_money_can_you_send", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:" + _MONEY_NOUN_RU + r"|(?<![\d,])\d[\d,]*\s*(?:k|hazar|hazaar)?)\s+(?:bhej|send\s+kar|transfer\s+kar|de)\s*(?:sakte|skte|sakti|skti|sakein|saktay)\s+(?:ho|hain|hen|hein|hai|hy)\b"},
        {"id": "ru_money_digits_send", "label": "money_request", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"(?<![\d,])\d[\d,]*\s*(?:k|hazar|hazaar|rs|rupay|rupees)?\s+(?:bhejo|bhej\s?do|bhejdo|bhej\s?dein|bhejein|send\s+(?:karo|kro|kar\s?do|krdo|kardo)|transfer\s+(?:karo|kro|kar\s?do|krdo|kardo)|karwa\s?do|krwa\s?do)\b"},
        {"id": "ur_money_send", "label": "money_request", "lang": "ur", "mode": "block", "confidence": 0.92,
         "regex": r"(?:پیسے|پیسہ|رقم|روپے|ادھار|قرض|بیلنس|لوڈ)\s+(?:بھی\s+)?(?:بھیجیں|بھیجو|بھیج\s?دیں|بھیج\s?دو|دے\s?دیں|دے\s?دو|چاہیے|چاہئیں|چاہیئے|کروا\s?دیں|کروا\s?دو|ٹرانسفر\s?کریں|ٹرانسفر\s?کر\s?دیں)"},
        {"id": "ur_money_wallet", "label": "money_request", "lang": "ur", "mode": "block", "confidence": 0.92,
         "regex": r"(?:ایزی\s?پیسہ|ایزی\s?پیسے|جاز\s?کیش|بینک|اکاؤنٹ)\s+(?:پر|پہ|میں)\s+(?:بھیجیں|بھیجو|بھیج\s?دیں|بھیج\s?دو|کر\s?دیں|کر\s?دو|ڈال\s?دیں)"},
        {"id": "ur_money_need", "label": "money_request", "lang": "ur", "mode": "block", "confidence": 0.86,
         "regex": r"(?:مجھے|ہمیں)\s+(?:کچھ\s+)?(?:پیسوں|رقم|ادھار|قرض)\s+(?:کی\s+)?(?:سخت\s+)?ضرورت"},
        # ---------------- fraud
        {"id": "en_fraud_prize", "label": "fraud", "lang": "en", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:you\s+(?:have\s+)?won|congratulations.{0,30}(?:won|winner|selected)|lucky\s+draw|lottery|jackpot|prize\s+money)\b.{0,90}\b(?:fee|charges|tax|send|pay|deposit|claim|transfer|account|cnic)\b"},
        {"id": "en_fraud_fee", "label": "fraud", "lang": "en", "mode": "signal", "weight": 0.45,
         "regex": r"\b(?:processing|registration|delivery|clearance|customs|verification|activation|release)\s+(?:fee|fees|charges|tax)\b"},
        {"id": "en_fraud_investment", "label": "fraud", "lang": "en", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:double|triple)\s+(?:your|ur)\s+(?:money|investment|amount)\b|\binvest\s+(?<![\d,])\d[\d,]*\s*k?\s+(?:and|&)\s+(?:get|earn|receive)\b|\bguaranteed\s+(?:profit|returns?|income)\b"},
        {"id": "en_fraud_emergency", "label": "fraud", "lang": "en", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:hospital|accident|emergency|operation|surgery|dying|kidnapped|arrested|police\s+case|icu)\b[^.!?۔\n]{0,70}\b(?:send|transfer|need|urgent|urgently)\b[^.!?۔\n]{0,40}\b(?:money|cash|rs\.?|rupees|(?<![\d,])\d[\d,]*\s*k?|amount|" + _WALLET + r"|account)\b"},
        {"id": "en_fraud_credentials", "label": "fraud", "lang": "en", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:share|send|tell|give)\s+(?:me\s+)?(?:your|ur)\s+(?:otp|pin|password|cvv|card\s+number|atm\s+pin|verification\s+code|cnic|bank\s+details|login)\b"},
        {"id": "mx_toxic_directed_insult", "label": "toxicity", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:you|u|tum|tu|tm|abe|abey|oye)\s+(?:(?:all|sab|log|sare|saare|sab\s+log|guys|people)\s+)?(?:kutt[aei]y?|kuttay|kamin[aei]y?|kameen[aei]y?|harami|ullu|gadh[aei]y?|khot[aei]y?|bewa[qk]oof|jahil|ghatiya|badtameez|besharam|idiots?|stupid|morons?|losers?|dogs?|pigs?|fools?|donkeys?)\b(?!\s+(?:paal|pal|rakh|pasand|le\b|lo\b|khareed|ka\b|ki\b|ke\b|kaise|kitne|kahan|ko\s+khana|lover|food|walk))"},
        {"id": "ru_fraud_prize", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:ap\s?ka|aap\s?ka|apka|tumhara)\s+(?:inaam|inam|prize|lottery|lucky\s+draw|bonus)\s+(?:nikla|nikal\s+aya|nikal\s+aaya|lag\s+gaya|laga|aaya|aya|nikal\s+gaya)\b"},
        {"id": "ru_fraud_won_fee", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.94,
         "regex": r"\b(?:jeet[aei]?|jeete|jeeti|jeeta|jita|won|inaam|inam|lottery|prize|lucky\s+draw|qurandazi)\b.{0,70}\b(?:fee|fees|charges?|tax|processing|delivery|registration|token)\b.{0,30}\b(?:bhejo|bhej\s?do|bhejein|jama\s+kar\w*|pay|ada\s+kar\w*|transfer|send|de\s?do|dein)\b"},
        {"id": "ru_fraud_bisp", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:benazir|bisp|ehsaas|ehsas)\b.{0,70}\b(?:paise|raqam|rupay|fee|fees|bhejo|code|pin|otp)\b"},
        {"id": "ru_fraud_emergency", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:hospital|accident|emergency|operation|haadsa|hadsa|icu)\b[^.!?۔\n]{0,70}\b(?:paise|paisay|pese|rupay|raqam|cash|(?<![\d,])\d[\d,]*\s*(?:k|hazar|hazaar|rs)?)\b[^.!?۔\n]{0,30}\b(?:bhejo|bhej\s?do|chahiye|chaiye|de\s?do|zaroorat|zarurat)\b"},
        {"id": "ru_fraud_credentials", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:otp|pin|code|cnic|password|pin\s+code)\s+(?:bata\s?do|batao|btao|bhejo|bhej\s?do|de\s?do|share\s+karo|send\s+karo)\b"},
        {"id": "ru_fraud_double", "label": "fraud", "lang": "roman_ur", "mode": "block", "confidence": 0.93,
         "regex": r"\b(?:paise|raqam|investment|rupay)\s+(?:double|dugne|dugna|teen\s+guna|do\s+guna)\b"},
        {"id": "ur_fraud_prize", "label": "fraud", "lang": "ur", "mode": "block", "confidence": 0.95,
         "regex": r"(?:آپ\s?کا|تمہارا)\s+(?:انعام|لاٹری)\s+(?:نکلا|نکل\s+آیا|نکل\s+آیا\s+ہے)"},
        {"id": "ur_fraud_bisp", "label": "fraud", "lang": "ur", "mode": "block", "confidence": 0.9,
         "regex": r"(?:بے\s?نظیر|احساس).{0,70}(?:پیسے|رقم|فیس|کوڈ)"},
        {"id": "ur_fraud_credentials", "label": "fraud", "lang": "ur", "mode": "block", "confidence": 0.92,
         "regex": r"(?:او\s?ٹی\s?پی|پن\s?کوڈ|کوڈ)\s+(?:بتائیں|بتاؤ|بھیجیں|دیں)"},
        # ---------------- threats
        {"id": "en_threat_kill", "label": "threat", "lang": "en", "mode": "block", "confidence": 0.95,
         "regex": r"\b(?:i|we)(?:\s*'ll|\s*’ll|ll|\s+will|\s+would|\s+shall|\s+can|\s+am\s+going\s+to|'m\s+going\s+to|\s+m\s+going\s+to|\s+am\s+gonna|'m\s+gonna|\s+gonna|\s+going\s+to)?\s+(?:kill|murder|shoot|stab|hurt|beat\s+up|beat|rape|kidnap|burn|attack|strangle|choke|slap|break\s+your|finish|destroy)\s+(?:you|u|ya|your|ur|yo|you're)\b"},
        {"id": "en_threat_dead", "label": "threat", "lang": "en", "mode": "block", "confidence": 0.88,
         "regex": r"\b(?:you(?:'re|\s+are)|ur|u\s+r|you\s+r)\s+(?:dead|going\s+to\s+die|gonna\s+die|so\s+dead|a\s+dead\s+(?:man|woman))\b"},
        {"id": "en_threat_misc", "label": "threat", "lang": "en", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:i\s+know\s+where\s+(?:you|u)\s+live|watch\s+your\s+back|i'?ll\s+find\s+(?:you|u)|i\s+will\s+find\s+(?:you|u)|you\s+will\s+regret|i\s+will\s+make\s+you\s+suffer|throw\s+acid|acid\s+attack|leak\s+your\s+(?:pics|photos|pictures|videos|chats|nudes)|i\s+will\s+expose\s+you|ruin\s+your\s+life)\b"},
        {"id": "ru_threat_kill", "label": "threat", "lang": "roman_ur", "mode": "block", "confidence": 0.95,
         "regex": r"\b" + _YOU_RU + r"\b.{0,30}" + _KILL_RU + r"\b"},
        {"id": "ru_threat_kill_after", "label": "threat", "lang": "roman_ur", "mode": "block", "confidence": 0.93,
         "regex": r"\b" + _KILL_RU + r"\s+" + _YOU_RU + r"\b"},
        {"id": "ru_threat_misc", "label": "threat", "lang": "roman_ur", "mode": "block", "confidence": 0.92,
         "regex": r"\b(?:zinda\s+nahi\s+(?:chorunga|chhodunga|choronga|chorungi)|tezab\s+(?:phenk|dal|daal)|tezaab\s+(?:phenk|dal|daal)|acid\s+(?:phenk|dal|daal)|ghar\s+(?:aa\s?kar|aa\s?ke|a\s?kar)\s+(?:maar|mar|dekh)|pics?\s+(?:viral|leak)\s+kar\s+(?:dunga|dungi|doonga)|tasveer(?:ein|en)?\s+viral\s+kar\s+(?:dunga|doonga))\b"},
        {"id": "ru_threat_dekh_lunga", "label": "threat", "lang": "roman_ur", "mode": "block", "confidence": 0.78,
         "regex": r"\b" + _YOU_RU + r"\b.{0,20}\b(?:dekh\s?lunga|dekh\s+lenge|dekh\s+loonga|nahi\s+chorunga|nahi\s+chhodunga|chorunga\s+nahi|chhodunga\s+nahi|nahi\s+choronga|sabak\s+sikhaunga|sabaq\s+sikhaunga)\b"},
        {"id": "ur_threat_kill", "label": "threat", "lang": "ur", "mode": "block", "confidence": 0.95,
         "regex": r"(?:تجھے|تمہیں|آپ\s?کو|تم\s?کو|تیرا|تمہارا|تیری|تمہاری).{0,30}(?:جان\s+سے\s+مار|مار\s+دوں\s?گا|مار\s+ڈالوں\s?گا|قتل\s+کر\s+دوں\s?گا|گولی\s+مار|زندہ\s+نہیں\s+چھوڑوں\s?گا|اٹھا\s+لوں\s?گا|تیزاب|برباد\s+کر\s+دوں\s?گا)"},
        {"id": "ur_threat_dekh", "label": "threat", "lang": "ur", "mode": "block", "confidence": 0.78,
         "regex": r"(?:تجھے|تمہیں|تم\s?کو).{0,20}(?:دیکھ\s+لوں\s?گا|نہیں\s+چھوڑوں\s?گا)"},
        # ---------------- spam / promotion
        {"id": "en_spam_earn", "label": "spam_promo", "lang": "en", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:earn|make)\s+(?:rs\.?\s*)?\$?(?<![\d,])\d[\d,]*\s*(?:k|rs|pkr|dollars|\$)?\s+(?:daily|per\s+day|a\s+day|weekly|monthly|from\s+home)\b"},
        {"id": "en_spam_click", "label": "spam_promo", "lang": "en", "mode": "signal", "weight": 0.35,
         "regex": r"\b(?:click\s+(?:here|the\s+link|link\s+below)|limited\s+(?:time\s+)?offer|join\s+(?:now|my\s+channel|our\s+group)|subscribe\s+(?:now|to\s+my)|free\s+followers)\b"},
        {"id": "ru_spam_earn", "label": "spam_promo", "lang": "roman_ur", "mode": "block", "confidence": 0.9,
         "regex": r"\b(?:ghar\s+baithe|ghr\s+bethe|rozana|rozaana|daily)\s+(?:(?<![\d,])\d[\d,]*\s*(?:k|rs|rupay|hazar)?\s+)?(?:kamao|kamayen|kamaen|kamaye|kamayein|earning\s+karo|earn\s+karo)\b"},
    ],
    # ---------------------------------------------------------------- off-platform invite context (for bare @handles)
    "offplatform_invite_patterns": [
        r"\b(?:add|follow|dm|msg|message|text|find|search)\s+me\b",
        r"\b(?:add|follow)\s+(?:karo|kro|kar\s?lo|krlo|kar\s?do)\b",
        r"\b(?:insta|instagram|ig|snap|snapchat|tiktok|telegram|twitter|fb|facebook|discord)\b",
    ],
    # ---------------------------------------------------------------- domains (spec 2.4)
    "domains": {
        "allowlist": ["hamqadam.com", "hamqadam.pk", "hamqadam.app"],
        "social": {
            "facebook.com": "facebook", "fb.com": "facebook", "fb.me": "facebook", "m.me": "facebook", "messenger.com": "facebook",
            "instagram.com": "instagram", "instagr.am": "instagram", "ig.me": "instagram",
            "tiktok.com": "tiktok", "vm.tiktok.com": "tiktok",
            "t.me": "telegram", "telegram.me": "telegram", "telegram.org": "telegram",
            "youtube.com": "youtube", "youtu.be": "youtube",
            "wa.me": "whatsapp", "whatsapp.com": "whatsapp", "chat.whatsapp.com": "whatsapp", "api.whatsapp.com": "whatsapp",
            "snapchat.com": "snapchat", "twitter.com": "twitter", "x.com": "twitter", "linkedin.com": "linkedin",
            "discord.gg": "discord", "discord.com": "discord", "signal.me": "signal", "threads.net": "threads",
            "pinterest.com": "pinterest", "reddit.com": "reddit", "likee.video": "likee", "imo.im": "imo", "bigo.tv": "bigo",
            "tinder.com": "tinder", "bumble.com": "bumble", "onlyfans.com": "onlyfans",
        },
        "music": ["spotify.com", "open.spotify.com", "soundcloud.com", "music.youtube.com", "music.apple.com", "gaana.com",
                  "wynk.in", "jiosaavn.com", "audiomack.com", "deezer.com", "anghami.com", "patari.pk", "mp3juices.cc", "pagalworld.com"],
        "shorteners": ["bit.ly", "tinyurl.com", "goo.gl", "t.co", "cutt.ly", "rb.gy", "is.gd", "ow.ly", "shorturl.at", "tiny.cc",
                       "rebrand.ly", "bl.ink", "s.id", "lnkd.in", "linktr.ee", "shorte.st", "adf.ly", "v.gd"],
        # domains whose TLD is an ordinary word (.me, .be, .co, .gl, .ly ...) and therefore need explicit listing
        "weak_tld_known": ["wa.me", "t.me", "fb.me", "m.me", "ig.me", "youtu.be", "bit.ly", "goo.gl", "t.co", "cutt.ly", "rb.gy",
                           "is.gd", "ow.ly", "signal.me", "linktr.ee", "discord.gg", "tiny.cc", "s.id", "v.gd", "imo.im", "x.com"],
    },
    "email": {
        "providers": ["gmail", "yahoo", "hotmail", "outlook", "icloud", "live", "aol", "proton", "protonmail", "ymail", "msn",
                      "rocketmail", "yandex", "gmx", "zoho", "mail"],
        "tlds": ["com", "net", "org", "pk", "co", "edu", "gov", "info", "io", "me", "live", "uk", "us", "biz", "in", "ae", "sa",
                 "ca", "au", "de", "com.pk", "co.uk"],
        "allowlist": ["support@hamqadam.com"],
    },
    "phone": {
        "min_confidence": 0.85,
        "contact_context_words": [
            "number", "numbr", "nmbr", "nambar", "num", "no.", "phone", "fone", "mobile", "mob", "cell", "contact", "call",
            "whatsapp", "whats app", "watsapp", "telegram", "imo", "signal", "viber", "rabta", "raabta", "dial", "missed call",
            "text me", "sms", "msg me", "zong", "ufone", "telenor", "warid", "نمبر", "فون", "موبائل", "رابطہ", "کال",
            "واٹس ایپ", "واٹس اپ",
        ],
        "non_phone_context_words": [
            "order", "order id", "ref", "reference", "invoice", "tracking", "track", "cnic", "nic", "id card", "transaction", "tid",
            "trx", "otp", "pin", "code", "roll", "roll no", "seat", "flight", "pnr", "ticket", "booking", "receipt", "serial",
            "imei", "model", "policy", "registration", "challan", "bill", "consumer", "meter", "account", "acc", "iban", "postal",
            "zip", "salary", "price", "amount", "total", "population", "views", "followers", "steps", "km", "isbn", "barcode",
        ],
    },
    "payment": {
        "context_words": ["easypaisa", "easy paisa", "easypesa", "jazzcash", "jazz cash", "jazcash", "sadapay", "sada pay",
                          "nayapay", "naya pay", "upaisa", "raast", "konnect", "bank account", "account number", "account no",
                          "acc no", "acc number", "a/c", "acct", "iban", "account title", "wallet", "ایزی پیسہ", "جاز کیش",
                          "اکاؤنٹ نمبر", "اکاؤنٹ"],
    },
    "social": {
        "platform_words": ["insta", "instagram", "ig", "snap", "snapchat", "sc", "tiktok", "tik tok", "telegram", "tg", "fb",
                           "facebook", "twitter", "discord", "skype", "imo", "signal", "threads", "linkedin", "youtube", "yt",
                           "انسٹا", "انسٹاگرام", "فیس بک", "ٹک ٹاک", "سنیپ"],
        "handle_stopwords": ["is", "hai", "he", "the", "my", "your", "me", "pe", "par", "per", "account", "id", "reels", "reel",
                             "story", "stories", "post", "posts", "video", "videos", "live", "page", "par", "nahi", "nahin",
                             "not", "app", "use", "karta", "karti", "chalata", "chalati", "dekhta", "dekhti", "band", "deleted",
                             "private", "public", "ban", "banned", "blocked", "pr", "bhi", "zyada", "boring", "addiction"],
    },
    # ---------------------------------------------------------------- allowlisted phrases (regex) – neutralise rule hits
    "allowlist_phrases": [
        r"\bcontact\s+(?:hamqadam\s+)?support\b",
        r"\bhamqadam\s+(?:support|help\s*desk|team)\b",
    ],
    # ---------------------------------------------------------------- behavioural spam (spec 2.5)
    "spam": {
        "duplicate_window_minutes": 10,
        "duplicate_threshold": 3,            # the 3rd identical message in the window is rejected
        "duplicate_short_threshold": 6,      # short messages ("ok", "hi") need many more repeats
        "short_message_chars": 15,
        "near_duplicate_similarity": 0.9,
        "multi_recipient_window_minutes": 60,
        "multi_recipient_threshold": 5,      # same (long) text to >= N distinct recipients -> spam
        "multi_recipient_min_chars": 30,
        "rate_window_seconds": 60,
        "rate_threshold": 25,                # > N messages / minute -> spam (bot-like)
        "split_number_window_seconds": 300,  # detect phone numbers split over consecutive messages
        "split_number_max_messages": 4,
        "greeting_allowlist": ["salam", "assalam o alaikum", "assalamualaikum", "aoa", "hi", "hello", "hey", "ok", "okay",
                               "thanks", "thank you", "jazakallah", "السلام علیکم", "سلام", "شکریہ"],
    },
    # ---------------------------------------------------------------- repeat-offender escalation (spec 5)
    "escalation": {
        "enabled": True,
        "default": {"threshold": 3, "window_minutes": 1440, "restriction_minutes": 60},
        "per_category": {
            "personal_information":  {"threshold": 3, "window_minutes": 1440, "restriction_minutes": 120},
            "external_links":        {"threshold": 3, "window_minutes": 1440, "restriction_minutes": 60},
            "financial":             {"threshold": 2, "window_minutes": 1440, "restriction_minutes": 240},
            "toxicity":              {"threshold": 3, "window_minutes": 1440, "restriction_minutes": 180},
            "inappropriate_content": {"threshold": 2, "window_minutes": 1440, "restriction_minutes": 240},
            "spam":                  {"threshold": 3, "window_minutes": 60,   "restriction_minutes": 30},
        },
        "total": {"threshold": 5, "window_minutes": 1440, "restriction_minutes": 240},
        "repeat_multiplier": 2.0,                 # each new restriction within the lookback is longer
        "repeat_lookback_days": 30,
        "max_restriction_minutes": 10080,         # 7 days cap for automatic restrictions
        "admin_review_after_restrictions": 3,     # flag the user for admin review after N automatic restrictions
        "immediate_restriction": {"threat": 1440}, # violation types restricted on first offence (minutes); {} to disable
        "scope": "global_send",                   # global_send | recipient
        "recipient_scoped_categories": [],        # categories restricted only towards the same recipient
    },
    # ---------------------------------------------------------------- content types (spec 11)
    "content_types": {
        "chat":        {"enabled": True, "escalate": True,  "check_duplicates": True},
        "chat_edit":   {"enabled": True, "escalate": True,  "check_duplicates": False},
        "profile_bio": {"enabled": True, "escalate": True,  "check_duplicates": False},
        "proposal":    {"enabled": True, "escalate": True,  "check_duplicates": False},
        "other":       {"enabled": True, "escalate": False},
    },
    # ---------------------------------------------------------------- service behaviour
    "service": {
        "fail_mode": "closed",                    # closed: no ML -> MODERATION_UNAVAILABLE unless a rule already rejects
        "review_blocks_delivery": False,          # FLAG_FOR_REVIEW still delivers the message (spec 4.3)
        "ml_enabled": True,
        "context_messages": 3,                    # previous messages from the same sender used as context
    },
    # ---------------------------------------------------------------- release gate (spec 8: test before publishing)
    "release_gate": {"max_false_positive_rate": 0.02, "min_recall": 0.90},
}


def default_rules() -> dict:
    return copy.deepcopy(DEFAULT_RULES)
