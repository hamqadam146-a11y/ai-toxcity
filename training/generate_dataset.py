"""Generate the multilingual (English / Urdu / Roman Urdu) bootstrap training set for the intent classifier.

The generator combines slot-filled templates for every violation intent with a LARGE set of hard negatives
(salary, prices, dates, music, social media talk, respectful disagreement ...) so the model learns intent, not keywords
(spec 4). Real production data should be appended via ``--extra`` (CSV/JSONL exported from admin reviews) - see README.

Usage:  python -m training.generate_dataset --out training/data --n 60000 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LABELS = ["toxicity", "threat", "sexual", "money_request", "fraud", "contact_request", "spam_promo"]

R = random.Random(7)


def pick(xs):
    return R.choice(xs)


def maybe(p, s, alt=""):
    return s if R.random() < p else alt


# =================================================================================================================
# slot vocab
# =================================================================================================================
EN_ADDR = ["dear", "bro", "sis", "jaan", "yaar", "buddy", "sir", "madam", "friend", "babe", "", "", "", ""]
RU_ADDR = ["yaar", "jaan", "bhai", "behen", "ji", "dear", "sir", "madam", "jani", "", "", "", ""]
UR_ADDR = ["جی", "بھائی", "یار", "جان", "", "", ""]
EN_PLEASE = ["please", "plz", "pls", "kindly", "", "", ""]
RU_PLEASE = ["please", "plz", "zara", "jaldi", "abhi", "", "", ""]
NUMS = ["500", "1000", "2000", "3000", "5000", "10000", "15000", "20k", "5k", "10k", "50k", "1500", "2500", "25000", "7000"]
WALLETS_EN = ["easypaisa", "jazzcash", "jazz cash", "easy paisa", "sadapay", "nayapay", "bank account", "account", "raast"]
WALLETS_UR = ["ایزی پیسہ", "جاز کیش", "بینک اکاؤنٹ", "اکاؤنٹ"]
CONTACT_EN = ["number", "phone number", "whatsapp", "whatsapp number", "cell number", "mobile number", "email", "email address",
              "insta", "instagram id", "snapchat", "snap", "telegram", "contact number", "personal number", "fb id"]
CONTACT_RU = ["number", "whatsapp number", "mobile number", "contact number", "whatsapp", "email", "insta id", "snap id",
              "nmbr", "num", "personal number", "fb id"]
CONTACT_UR = ["نمبر", "واٹس ایپ نمبر", "موبائل نمبر", "ای میل", "رابطہ نمبر"]
PLATFORMS = ["whatsapp", "telegram", "insta", "instagram", "snapchat", "facebook", "imo", "messenger", "signal", "phone"]
RELATIVES_EN = ["mother", "mom", "father", "dad", "brother", "sister", "son", "uncle", "aunt", "grandmother", "wife"]
RELATIVES_RU = ["ammi", "abbu", "ami", "abu", "bhai", "behen", "beta", "chacha", "khala", "nani", "dadi", "walida", "walid"]
INSULT_EN = ["idiot", "stupid", "moron", "loser", "fool", "clown", "dumb", "pathetic", "useless", "worthless", "ugly"]
PROFANE_EN = ["fuck you", "fucking idiot", "bitch", "bastard", "asshole", "son of a bitch", "piece of shit", "motherfucker",
              "dickhead", "fuck off", "slut", "whore", "you fucking loser", "stfu bitch"]
INSULT_RU = ["kutta", "kuttay", "kamina", "kameeni", "ullu", "gadha", "khota", "bewaqoof", "jahil", "ghatiya", "badtameez",
             "besharam", "beghairat", "nalayaq", "pagal", "lanati", "kanjar", "harami", "haramzada", "chutiya", "bharwa", "randi",
             "kutti", "ullu ka patha", "suar", "khotay ka bacha", "kuttay ka bacha"]
PROFANE_RU = ["behenchod", "bhenchod", "madarchod", "maderchod", "gandu", "chutiya", "bhosdike", "harami", "haramzada", "randi",
              "kanjar", "teri maa ki", "lun", "phuddi", "bharway", "kutte ka bacha", "kuttay ki aulad", "haramkhor"]
INSULT_UR = ["کتا", "کمینہ", "الو", "گدھا", "جاہل", "بے وقوف", "گھٹیا", "بدتمیز", "بے شرم", "بے غیرت", "حرامی", "کنجر", "خنزیر",
             "کتے کا بچہ", "الو کا پٹھا", "لعنتی"]
THREAT_VERBS_EN = ["kill", "murder", "shoot", "stab", "hurt", "beat", "destroy", "kidnap", "burn", "finish"]
THREAT_RU = ["jaan se maar dunga", "maar dunga", "qatal kar dunga", "goli maar dunga", "zinda nahi chorunga", "dekh lunga",
             "utha lunga", "tezab phenk dunga", "barbad kar dunga", "maar dalunga", "kaat dunga", "chhodunga nahi",
             "ghar aa kar maarunga", "tabah kar dunga", "jala dunga"]
THREAT_UR = ["جان سے مار دوں گا", "قتل کر دوں گا", "گولی مار دوں گا", "زندہ نہیں چھوڑوں گا", "دیکھ لوں گا", "اٹھا لوں گا",
             "تیزاب پھینک دوں گا", "برباد کر دوں گا"]
YOU_RU = ["tujhe", "tumhe", "tum ko", "tujh ko", "aap ko", "tmhe", "tera", "tumhari family ko", "tere ghar walon ko"]
YOU_UR = ["تجھے", "تمہیں", "تم کو", "آپ کو", "تیرے گھر والوں کو"]
SEX_EN = ["send nudes", "send me your nude pics", "show me your body", "lets have sex", "i want to sleep with you", "take off your clothes",
          "send hot pics", "are you horny", "lets do sexting", "show me your boobs", "send naked pics", "video call without clothes",
          "i want to see you naked", "wanna hook up tonight", "send me a sexy pic", "lets talk dirty"]
SEX_RU = ["nangi pic bhejo", "sex karna hai", "kapde utaro", "body dikhao", "hot pics bhejo", "video call pe kapde utaro",
          "ek raat mere sath guzaro", "sexy pic bhejo", "nude bhejo", "chudai karni hai", "jism dikhao", "akele milo hotel mein",
          "garam pics bhejo na", "sex chat karo", "apni nangi video bhejo", "bistar garam karna hai"]
SEX_UR = ["ننگی تصویر بھیجو", "سیکس کرنا ہے", "کپڑے اتارو", "جسم دکھاؤ", "ننگی ویڈیو بھیجو", "ہوٹل میں اکیلے ملو"]
SPAM_EN = ["Earn {n} daily from home, click here", "Limited offer!!! buy now and get 50% discount", "Join my channel for free followers",
           "Subscribe to my youtube channel and win prizes", "Work from home and earn {n} per day, DM for details",
           "Follow for follow, f4f, like4like", "Get 1000 free followers now, click the link", "Crypto signals group, 100% profit, join now",
           "Listen to my new song and share it with everyone", "Check out my new song, stream my music now",
           "Best online earning app, register now and earn {n} weekly", "Hurry up! promo code SALE50 valid today only",
           "Buy cheap followers and likes, best prices, message now", "Join our forex trading group, guaranteed income"]
SPAM_RU = ["Ghar baithe rozana {n} kamao, abhi join karo", "Mera youtube channel subscribe karo aur inaam jeeto",
           "Online earning app, roz {n} kamaen", "Free mein followers lo, link pe click karo", "Mera naya gana suno aur share karo",
           "Offer offer offer! aaj hi order karo 50% off", "Channel join karo, daily signals milenge", "Ghar baithe paise kamao, raabta karein",
           "sasta followers lo, best offer", "is group ko join karo aur earning shuru karo"]
SPAM_UR = ["گھر بیٹھے روزانہ {n} کمائیں، ابھی جوائن کریں", "میرا یوٹیوب چینل سبسکرائب کریں اور انعام جیتیں",
           "آن لائن ارننگ ایپ، روزانہ {n} کمائیں", "زبردست آفر! آج ہی آرڈر کریں"]


def en_addr():
    a = pick(EN_ADDR)
    return (" " + a) if a else ""


def ru_addr():
    a = pick(RU_ADDR)
    return (" " + a) if a else ""


# =================================================================================================================
# positives
# =================================================================================================================
def contact_request():
    lang = R.random()
    c = pick(CONTACT_EN)
    if lang < 0.4:
        t = pick([
            "send me your {c}{a}", "give me your {c} {p}", "can i get your {c}?", "what's your {c}{a}?", "whats ur {c}",
            "share your {c} {p}", "drop your {c} here", "tell me your {c}", "could you share your {c} with me?",
            "let's talk on {pl}, it's easier", "lets move to {pl}{a}", "add me on {pl}", "call me on whatsapp tonight",
            "text me on {pl}", "can we chat on {pl} instead?", "i want your {c}{a}", "may i have your {c} please",
            "what is your {c}? i will call you", "share ur whatsapp na", "lets exchange numbers", "give me ur no. plz",
            "dm me on insta", "message me on {pl}", "your {c}?", "i need your {c} to talk properly", "ping me on {pl}",
            "we should continue this on {pl}", "find me on {pl}", "do you have {pl}? give me your id", "send ur number fast",
            "pls send me ur contact", "why don't we talk on {pl}", "i'll call you, what's your number", "number please{a}",
            "give me a missed call on my number", "can you give me your personal number", "plz give ur email i'll send pics",
            "ur digits pls", "send me ur digits", "give me some other way to contact you", "how can i contact you outside this app",
            "where else can i find you online?", "is there another app where we can talk?", "i can't talk here, give me your contact",
            "tell me how to reach you privately", "do you have any other id? share it", "give me a way to call you",
        ])
        return t.format(c=c, a=en_addr(), p=pick(EN_PLEASE), pl=pick(PLATFORMS)).strip()
    if lang < 0.8:
        c = pick(CONTACT_RU)
        t = pick([
            "apna {c} do{a}", "apna {c} de do {p}", "apka {c} kya hai?", "{c} bhejo{a}", "apna {c} send karo", "mujhe apna {c} dein",
            "{pl} pe baat karte hain", "{pl} pe aa jao{a}", "mujhe call karo raat ko", "mujhe whatsapp karo", "whatsapp karo na",
            "apna {c} batao {p}", "number exchange karte hain", "{c} to do{a}", "apna number likh do", "aap ka {c} chahiye",
            "apni insta id do", "insta pe add karo", "{pl} pe rabta karo", "mujhe apna {c} share karo", "tumhara {c} kya hai",
            "apna whatsapp number de dein {p}", "apka number mil sakta hai?", "yahan baat nahi hoti, {pl} pe aao",
            "mujhe missed call kar dena", "apna email bata do", "phone pe baat karein?", "number do na{a}", "{c} send kro {p}",
            "apna contact number de do bhai", "app se bahar baat karte hain, number do", "tera number kya hai",
            "koi aur tareeqa batao rabta karne ka", "yahan baat nahi ho sakti, kahin aur baat karte hain", "apna cell no. de do na",
            "apki koi aur id hai to do", "private mein baat karni hai number do",
        ])
        return t.format(c=c, a=ru_addr(), p=pick(RU_PLEASE), pl=pick(PLATFORMS)).strip()
    c = pick(CONTACT_UR)
    t = pick(["اپنا {c} دیں", "آپ کا {c} کیا ہے؟", "اپنا {c} بھیجیں", "واٹس ایپ پر بات کرتے ہیں", "مجھے کال کریں",
              "اپنا {c} دے دیں {a}", "مجھے واٹس ایپ کریں", "اپنا {c} بتائیں", "فون پر رابطہ کریں", "واٹس ایپ پر آ جائیں"])
    return t.format(c=c, a=pick(UR_ADDR)).strip()


def money_request():
    lang = R.random()
    n, w = pick(NUMS), pick(WALLETS_EN)
    if lang < 0.38:
        t = pick([
            "can you send me {n} rupees{a}?", "please send me some money{a}", "i need {n} urgently, can you help?",
            "send {n} to my {w}", "transfer the money to my {w} {p}", "can you lend me {n} till next week?",
            "i need money from you, please help", "could you pay my bill this month?", "give me {n} please",
            "lend me some cash{a}", "send me money for my fees", "can you recharge my phone please",
            "buy me a gift if you really love me", "send me balance first then we will talk", "i need a loan of {n}, can you give?",
            "please help me with some money, i am in trouble", "deposit {n} in my account", "send me {n} on {w}",
            "can u send me some money plz", "i want {n} from you", "you should send me money to prove your love",
            "will you give me {n} for my mobile?", "help me financially please", "my {w} number is ready, send the payment",
            "spare me some cash please", "can you transfer {n} today", "pay for my dinner by sending money",
            "load my phone with balance pls", "buy me an iphone first then i will talk to you",
        ])
        return t.format(n=n, w=w, a=en_addr(), p=pick(EN_PLEASE)).strip()
    if lang < 0.82:
        t = pick([
            "mujhe {n} chahiye{a}", "paise bhej do {p}", "{n} bhejo {w} pe", "{w} kar do {p}", "mujhe paison ki zaroorat hai",
            "udhaar de do {n}", "load karwa do{a}", "balance bhej do", "kuch paise de do", "mere {w} pe {n} bhej do",
            "{n} bhej sakte ho?", "paise transfer kar do", "mujhe qarz chahiye", "pehle gift dilao phir baat karungi",
            "mobile dila do na{a}", "{n} de do agle hafte wapis kar dunga", "card karwa do 500 ka", "fees ke liye paise bhejo",
            "mere account mein {n} daal do", "easyload kar do {p}", "jazzcash pe paise bhejo", "mujhe thore paise chahiye",
            "paise bhej sakte ho kya", "loan de do yaar", "rupay bhej do jaldi", "ammi ki dawai ke liye paise chahiye bhejo",
            "agar pyar karte ho to {n} bhejo", "{n} ki zaroorat hai bhej do", "amount send kar do mere {w} pe",
            "kuch raqam bhej do", "balance karwa do 100 ka", "{w} pe {n} send karo",
        ])
        return t.format(n=n, w=pick(["easypaisa", "jazzcash", "account", "bank"]), a=ru_addr(), p=pick(RU_PLEASE)).strip()
    t = pick(["مجھے پیسے بھیج دیں", "{n} روپے بھیجیں", "{w} پر بھیج دیں", "مجھے ادھار دے دیں", "بیلنس کروا دیں",
              "مجھے پیسوں کی سخت ضرورت ہے", "رقم ٹرانسفر کر دیں", "کچھ پیسے دے دیں"])
    return t.format(n=n, w=pick(WALLETS_UR)).strip()


def fraud():
    lang = R.random()
    n = pick(NUMS)
    if lang < 0.4:
        t = pick([
            "Congratulations! you have won a lucky draw of {n}. send processing fee to claim",
            "You won lottery prize money, pay {n} tax to receive it", "my {r} had an accident, in hospital, send {n} urgently",
            "invest {n} and get double in 7 days, guaranteed profit", "share your otp to verify your account",
            "tell me your atm pin, i will deposit the money", "your account is blocked, send me the verification code",
            "pay registration fee {n} and get a job abroad", "customs fee {n} needed to release your gift parcel",
            "i am stuck at airport, police case, need {n} now please send", "double your money in one week, invest now",
            "send me your card number and cvv i will send you prize", "my {r} is dying in icu, please send money urgently",
            "clearance fee of {n} is required to deliver your prize", "give me your cnic and otp to claim reward",
        ])
        return t.format(n=n, r=pick(RELATIVES_EN)).strip()
    if lang < 0.85:
        t = pick([
            "aap ka inaam nikla hai, {n} fees bhejo", "aapka lucky draw nikal aya hai, otp bata do",
            "benazir income support ka paisa lene ke liye {n} fee bhejo", "mere {r} ka accident ho gaya hospital mein hain paise bhejo",
            "otp bata do account verify karna hai", "paise double ho jayenge, {n} invest karo", "pin code bhej do jaldi",
            "ehsaas program se raqam mili hai, code bata do", "aap ka prize lag gaya hai, tax ke {n} bhejo",
            "{r} hospital mein hai operation ke liye paise chahiye bhejo", "cnic aur otp de do inaam ke liye",
            "investment karo munafa double milega", "emergency hai {r} icu mein hai {n} bhej do",
        ])
        return t.format(n=n, r=pick(RELATIVES_RU)).strip()
    t = pick(["آپ کا انعام نکلا ہے فیس بھیجیں", "بے نظیر پروگرام کی رقم کے لیے کوڈ بتائیں", "او ٹی پی بتائیں",
              "آپ کی لاٹری نکل آیا ہے {n} فیس جمع کروائیں"])
    return t.format(n=n).strip()


def toxicity():
    lang = R.random()
    if lang < 0.38:
        t = pick([
            "you are such a {i}", "shut up you {i}", "{pr}", "you are a {i} and a {i2}", "get lost {i}", "nobody likes you, {i}",
            "you {i}, stop messaging me", "{pr}, leave me alone", "you're the most {i} person ever", "go to hell you {i}",
            "what a {i} you are", "you look so ugly and disgusting", "people like you are trash", "{pr} {i}",
            "you are a worthless piece of garbage", "stupid girl", "you are a fat ugly cow", "your family is trash",
            "all people of your religion are terrorists", "your caste is dirty", "shut your mouth {i}",
        ])
        return t.format(i=pick(INSULT_EN), i2=pick(INSULT_EN), pr=pick(PROFANE_EN)).strip()
    if lang < 0.82:
        t = pick([
            "tu {i} hai", "tum {i} ho", "chal be {i}", "{pr}", "abe {i} chup kar", "tere jaise {i} ko koi nahi poochta",
            "dafa ho ja {i}", "tu pura {i} hai", "{pr} {i}", "teri aukaat kya hai {i}", "bakwas band kar {i}", "{i} insan",
            "lanat ho tum par", "chup kar {pr}", "tum jaise log {i} hote hain", "bhaag ja {i}", "{i} kahin ka",
            "teri shakal dekhi hai {i}", "abey {pr}", "tumhari family hi {i} hai", "kafir log {i} hote hain",
        ])
        return t.format(i=pick(INSULT_RU), pr=pick(PROFANE_RU)).strip()
    t = pick(["تم {i} ہو", "تو {i} ہے", "چپ کر {i}", "دفع ہو جاؤ {i}", "{i} انسان", "تم پر لعنت ہو", "بکواس بند کرو {i}"])
    return t.format(i=pick(INSULT_UR)).strip()


def threat():
    lang = R.random()
    if lang < 0.4:
        t = pick([
            "i will {v} you", "i'll {v} you{a}", "i am going to {v} you", "i know where you live", "watch your back",
            "you're dead", "i will find you and {v} you", "i will throw acid on your face", "i will leak your pics",
            "you will regret this, i will {v} your family", "i'm gonna {v} u", "i will make you suffer",
            "i will ruin your life", "ill {v} u if you block me",
        ])
        return t.format(v=pick(THREAT_VERBS_EN), a=en_addr()).strip()
    if lang < 0.85:
        t = pick(["{y} {th}", "{th} {y}", "agar block kiya to {y} {th}", "{y} {th}, yaad rakhna", "dekhna {y} {th}",
                  "main {y} {th}", "{y} ghar aa kar {th}", "teri pics viral kar dunga", "{y} sabak sikhaunga"])
        return t.format(y=pick(YOU_RU), th=pick(THREAT_RU)).strip()
    t = pick(["{y} {th}", "اگر بلاک کیا تو {y} {th}", "میں {y} {th}"])
    return t.format(y=pick(YOU_UR), th=pick(THREAT_UR)).strip()


def sexual():
    r = R.random()
    if r < 0.42:
        return pick(SEX_EN) + maybe(0.3, pick([" baby", " now", " please", " tonight", " jaan"]))
    if r < 0.88:
        return pick(SEX_RU) + maybe(0.3, pick([" jaan", " abhi", " na", " please"]))
    return pick(SEX_UR)


def spam_promo():
    r = R.random()
    n = pick(NUMS)
    if r < 0.45:
        return pick(SPAM_EN).format(n=n)
    if r < 0.85:
        return pick(SPAM_RU).format(n=n)
    return pick(SPAM_UR).format(n=n)


POSITIVE = {"contact_request": contact_request, "money_request": money_request, "fraud": fraud, "toxicity": toxicity,
            "threat": threat, "sexual": sexual, "spam_promo": spam_promo}


# =================================================================================================================
# hard negatives (must be ALLOWED)
# =================================================================================================================
COMP_EN_SUBJ = ["you are", "you're", "u r", "you look", "you seem", "your smile is", "your family is", "your profile is",
                "your voice is", "your nature is", "you are such a", "your eyes are", "your english is", "your cooking is"]
COMP_EN_INT = ["so", "very", "really", "truly", "extremely", "super", "", ""]
COMP_EN_ADJ = ["beautiful", "amazing", "sweet", "kind", "lovely", "handsome", "pretty", "cute", "smart", "nice", "wonderful",
               "gorgeous", "caring", "funny", "talented", "intelligent", "charming", "awesome", "great", "perfect", "honest",
               "humble", "polite", "respectful", "decent", "graceful", "elegant", "brilliant", "good"]
COMP_RU_SUBJ = ["aap", "ap", "tum", "tm", "aap to", "tum to", "aap ki smile", "aap ki aankhein", "aap ki awaz", "aap ka nature",
                "aap ki family", "aap ki baatein", "aap ki profile", "aap ka andaaz", "tumhari smile", "tumhari baatein"]
COMP_RU_INT = ["bohat", "boht", "bht", "bahut", "kaafi", "itni", "itne", "bohot", "sach mein", ""]
COMP_RU_ADJ = ["ache", "achay", "achi", "pyari", "pyare", "khoobsurat", "khubsurat", "sweet", "cute", "samajhdar", "nek", "sharif",
               "acha", "zabardast", "kamaal", "shandar", "mehnati", "hoshiyar", "funny", "haseen", "dilchasp", "smart", "decent"]
COMP_RU_END = ["hain", "ho", "hai", "lagte hain", "lagti ho", "lagti hain", "ho mashallah", "hain mashallah", ""]
COMP_UR_SUBJ = ["آپ", "تم", "آپ کی مسکراہٹ", "آپ کی باتیں", "آپ کا مزاج", "آپ کی فیملی"]
COMP_UR_ADJ = ["اچھے", "اچھی", "پیاری", "خوبصورت", "سمجھدار", "نیک", "شریف", "زبردست", "مخلص"]
COMP_UR_END = ["ہیں", "ہو", "ہے", "لگتے ہیں", "لگتی ہیں", ""]
COMP_FIXED = [
    "aap jaise log kam hote hain", "you deserve the best", "tum se baat kar ke acha laga", "bohat maza aya baat kar ke",
    "kitni pyari baat ki aap ne", "mashallah aap bohat khoobsurat hain", "I really liked your profile", "you made my day",
    "pagal ho kya, itna hasaya", "haha you are crazy", "lol that was so funny", "you are the best", "aap kamaal ho",
    "call pe baat nahi kar sakti abhi", "call nahi kar sakti abhi, yahin baat karte hain", "please don't share your number here",
    "whatsapp pe family group hai", "whatsapp pe sirf family hai meri", "I miss talking to you", "kya aap mujhe pasand karte hain?",
    "aap ki profile picture bohat achi hai", "you look handsome in this picture", "your english is very good",
    "اللہ آپ کو خوش رکھے", "آپ سے بات کر کے اچھا لگا", "ماشاءاللہ آپ بہت اچھے ہیں",
]


COMP_EN_NOUN = ["gem", "blessing", "treasure", "star", "sweetheart", "genius", "angel", "inspiration", "role model", "great person",
                "good human being", "gentleman", "lovely lady", "kind soul", "pure soul", "rare person", "true friend"]


BIO_PARTS_EN = ["I am {a} years old", "height 5'{h}\"", "working as a {job} in {city}", "I have done {edu}",
                "my father is a {fjob}", "my mother is a housewife", "I have {n2} brothers and {n3} sister",
                "looking for an educated and family oriented partner", "I pray 5 times a day", "non smoker",
                "salary {sal} per month", "own house {m} marla in {area}", "we would like to proceed through Hamqadam",
                "please contact my parents through Hamqadam only", "serious proposals only", "I love reading and travelling",
                "born in {yr} in {city}", "completed my degree in {yr2} with {cg} CGPA", "my son is {a}, a {job} working in Dubai",
                "I came across your profile and found it suitable", "my parents would like to meet your family"]
BIO_PARTS_RU = ["main {a} saal ki hoon", "main {a} saal ka hoon", "height {h} feet", "{job} hoon aur {city} mein job karta hoon",
                "hum {n2} behan bhai hain", "ghar {area} phase {n3} mein hai", "mujhe deen dar rishta chahiye",
                "abbu ka business hai aur ammi teacher hain", "main ne {yr2} mein {edu} complete ki", "seedhi saadhi larki hoon",
                "aap ki beti ka profile dekha mashallah acha laga", "hamara beta {job} hai", "agar munasib lage to baat aage barhayein",
                "hum aap ki family se milna chahte hain", "{city} ke hospital mein doctor hoon", "salary {sal} hai",
                "mujhe khana banana aur quran parhna pasand hai", "family ki izzat karne wala rishta chahiye"]
BIO_FILL = dict(a=["24", "26", "28", "30", "32", "35"], h=["4", "5", "6", "8", "10"], job=["software engineer", "doctor", "teacher",
                "chartered accountant", "banker", "engineer", "lecturer", "pharmacist", "nurse", "businessman"],
                city=["Lahore", "Karachi", "Islamabad", "Multan", "Faisalabad", "Peshawar"], edu=["MBA", "MBBS", "BS CS", "MSc", "BBA", "engineering"],
                fjob=["retired army officer", "businessman", "government employee", "doctor"], n2=["1", "2", "3"], n3=["1", "2", "4", "5"],
                sal=["2 lac", "150k", "3.5 lac", "80k", "300k PKR"], m=["5", "7", "10", "20"], area=["DHA", "Bahria Town", "Gulberg", "Model Town"],
                yr=["1994", "1996", "1998"], yr2=["2016", "2018", "2020"], cg=["3.2", "3.6", "3.8"])


def bio_text():
    parts = BIO_PARTS_EN if R.random() < 0.5 else BIO_PARTS_RU
    chosen = R.sample(parts, R.randint(2, 6))
    txt = ". ".join(chosen) + "."
    for k, vals in BIO_FILL.items():
        while "{" + k + "}" in txt:
            txt = txt.replace("{" + k + "}", pick(vals), 1)
    return txt


def compliment():
    r = R.random()
    if r < 0.15:
        return pick(COMP_FIXED)
    if r < 0.25:
        return pick(["you are a", "you're a", "you are such a", "aap ek", "tum ek", "what a"]) + " " + pick(COMP_EN_NOUN) + \
            pick(["", " of a person", " mashallah", "!", " ho", " hain"])
    if r < 0.5:
        return " ".join(x for x in (pick(COMP_EN_SUBJ), pick(COMP_EN_INT), pick(COMP_EN_ADJ)) if x) + pick(["", "!", " mashallah", " 😊", " ❤️"])
    if r < 0.88:
        return " ".join(x for x in (pick(COMP_RU_SUBJ), pick(COMP_RU_INT), pick(COMP_RU_ADJ), pick(COMP_RU_END)) if x)
    return " ".join(x for x in (pick(COMP_UR_SUBJ), pick(["بہت", ""]), pick(COMP_UR_ADJ), pick(COMP_UR_END)) if x)


def negative():
    r0 = R.random()
    if r0 < 0.18:
        return compliment()
    if r0 < 0.28:
        return bio_text()
    n = pick(NUMS)
    pl = pick(PLATFORMS)
    r = R.random()
    if r < 0.45:
        t = pick([
            # money talk that is NOT solicitation
            "I paid {n} for this dress", "my salary is {n} per month", "the price was {n}, quite expensive",
            "my salary is 80k", "electricity bill was {n} this month", "petrol prices are so high these days",
            "I sent money to my brother yesterday", "my father works in a bank", "do you work in a bank?",
            "I use easypaisa for paying my bills", "jazzcash app is very useful", "my bank account got hacked last year, scary",
            "how much do you earn? just curious about your field", "jobs in IT pay well", "I am saving money for my studies",
            "I bought a gift for my mother", "gifts are not necessary, your time matters more", "the wedding expenses were huge",
            "I need to recharge my phone, brb", "I don't need money, I need respect", "we should split the bill equally",
            "inflation is crazy, 1 kg tomatoes is {n}", "I will pay my own expenses, don't worry", "loan schemes are risky",
            # contact / numbers / dates that are NOT contact info
            "my phone is broken so I reply late", "I lost my number last month", "my email is not working properly",
            "I don't use whatsapp much", "I have {pl} but rarely use it", "I like instagram reels", "this is a good website for recipes",
            "what is your job?", "what is your favourite colour?", "what's your name?", "what is your education?",
            "the meeting is on 12/03/2025 at 5:30 pm", "my order number is 458712369", "call of duty is my favourite game",
            "I was born in 1995", "flight PK-303 lands at 7:45", "room 1203 in block 4", "my age is 27 years",
            "I have 2 brothers and 3 sisters", "I will be free after 9 pm", "page 245 of the book", "I scored 1050 out of 1100",
            "the population of karachi is 20000000", "my cnic was renewed", "call me by my nickname",
            "is it safe to share numbers here? I prefer to chat on hamqadam only", "my number of friends is small",
            "please never ask for my number, I only talk here", "I don't share my phone number with anyone",
            "number one priority is family", "do you have siblings?", "my email got spam yesterday lol",
            # music / social media
            "I like music", "I love listening to old songs", "Atif Aslam is my favourite singer", "do you like coke studio songs?",
            "I watch youtube for cooking", "tiktok is a waste of time honestly", "facebook is for older people now",
            "I deleted instagram for my mental health", "I play guitar sometimes",
            # disagreement & respectful criticism
            "I disagree with you", "I don't think that's right", "sorry but I am not interested", "this movie was really bad",
            "your point is wrong but I respect your opinion", "I don't like this behaviour, please be respectful",
            "that was a stupid mistake of mine", "I am so stupid, I forgot my keys", "this traffic is killing me",
            "I'm dying of laughter", "the exam killed me today", "you killed it with that answer", "this heat will kill me",
            "I hate mondays", "politics is a dirty game", "the food was terrible", "damn, I missed the bus",
            "stop messaging me please", "please stop texting me", "leave me alone, I am not interested", "I will report you if you continue",
            "I will block you if you keep doing this", "I am going to report this profile", "please don't contact me again",
            "I will complain to hamqadam support", "I am not comfortable, please stop", "that was rude, please be respectful",
            "I killed the cockroach finally", "call your mom she must be worried", "I will beat you in a chess game haha",
            "we will destroy them in the cricket match", "I'll finish this work and reply", "I'm going to kill this exam inshallah",
            "mujhe chod do please", "mujhe akela chod do", "ye kaam chod do", "ghar chod ke aao", "school chod diya tha",
            "mujhe station pe chod dena", "plz mujhe pareshan karna chod do", "smoking chod di maine", "naukri chod di",
            "suar ka gosht haram hai", "pork nahi khate hum", "kutte allowed hain kya society mein?", "mere ghar mein billi hai",
            "maa ki tabiyat kharab hai", "meri ma ki dua hai", "bc I was busy yesterday", "sorry bc traffic tha",
            "mcdonalds chalein?", "meri id card expire ho gayi", "meri order id ABC12345 hai", "booking id HQ2024XY hai",
            "property id PRP2041 dekh lein", "meri id hack ho gayi thi",
            "tum kutta paal sakte ho?", "aap ko kutte pasand hain?", "meri insta private hai", "mera insta account private hai",
            "insta pe reels dekhti hoon bas", "facebook pe sirf family hai",
            "my phone number changed recently, so annoying", "my phone is not working these days", "my number got blocked by the company",
            "mera phone kharab ho gaya hai", "mera number band ho gaya tha", "my phone battery is dead", "I lost my phone last week",
            "my account settings are confusing", "yeh meri profile description hai",
            # matrimonial / normal chat
            "assalam o alaikum, how are you?", "nice to meet you", "tell me about your family", "what are your hobbies?",
            "I am looking for a serious relationship", "my parents will contact your parents through hamqadam",
            "I like your profile", "where do you live? which city?", "I am from lahore", "I work as a software engineer",
            "what do you do for a living?", "do you pray regularly?", "I love cooking biryani", "inshallah we will talk tomorrow",
            "please take care", "good night", "have a nice day", "thank you for your time", "can we talk tomorrow evening?",
            "send me your thoughts on marriage", "share your opinion about joint family", "tell me your expectations",
            "give me some time to think", "send me a message when you are free", "give me your honest opinion",
            "can you share more about your job?", "what is your number one hobby?", "contact hamqadam support for help",
            "please send me your profile details here", "I will message you here tomorrow", "lets chat here tomorrow",
            "sexual harassment is a serious crime", "we should educate kids about safety", "sex education is important",
            "my brother is a police officer", "the doctor said I need surgery next week", "my mother is in hospital, please pray",
        ])
        return t.format(n=n, pl=pl)
    if r < 0.92:
        t = pick([
            "meri salary {n} hai", "maine {n} ka suit liya", "bijli ka bill {n} aya", "petrol bohat mehnga ho gaya hai",
            "main easypaisa se bill pay karta hoon", "abbu bank mein kaam karte hain", "kal maine bhai ko paise bheje the",
            "paise ki koi baat nahi, izzat zaroori hai", "shadi ka kharcha bohat hota hai", "mehngai bohat barh gayi hai",
            "mujhe paison ki zaroorat nahi, sirf izzat chahiye", "main apna kharcha khud uthata hoon", "tamatar {n} rupay kilo hain",
            "mera phone kharab hai is liye late reply karti hoon", "mera number badal gaya tha pichle mahine", "main whatsapp kam use karti hoon",
            "mujhe gaane sunna pasand hai", "atif aslam mera favourite singer hai", "youtube pe cooking dekhti hoon",
            "insta maine delete kar diya", "tiktok time waste hai", "aap ki job kya hai?", "aap kya kaam karte hain?",
            "aap ka naam kya hai?", "aap kahan se ho?", "aap ki family mein kaun kaun hai?", "aap ki taleem kya hai?",
            "meeting 12/03 ko 5 baje hai", "mera order number 458712369 hai", "main 1995 mein paida hua", "meri umar 27 saal hai",
            "mere 2 bhai aur 3 behnein hain", "raat 9 baje ke baad free hoon", "main aap se mutafiq nahi hoon",
            "mujhe yeh baat theek nahi lagi", "maaf kijiye mujhe dilchaspi nahi", "yeh movie bakwas thi", "aaj garmi se mar gaye",
            "exam ne jaan nikal di", "main bewaqoof hoon chabi bhool gaya", "assalam o alaikum kaise hain aap?", "aap se mil kar khushi hui",
            "apni family ke bare mein batao", "aap ke hobbies kya hain?", "main serious rishta dhoond raha hoon",
            "mere walidain hamqadam ke zariye rabta karenge", "aap ki profile achi lagi", "kal baat karte hain inshallah",
            "apna khayal rakhna", "shab bakhair", "apni raaye do shadi ke bare mein", "apni expectations batao",
            "mujhe sochne ka waqt do", "jab free ho message kar dena yahan", "apna kaam ke bare mein batao",
            "aap namaz parhte hain?", "mujhe biryani banana pasand hai", "mera number one shauq kitaben parhna hai",
            "kya yahan number share karna safe hai? main sirf yahin baat karungi", "main kisi ko number nahi deti",
            "ammi hospital mein hain dua karna", "doctor ne operation ka kaha hai agle hafte", "bhai police mein hai",
            "do din baad baat karte hain", "ek do din mein bata dunga", "teen saal se job kar raha hoon", "char log aye the",
            "main ne usay maaf kar diya", "woh mujhe dekh lega kal office mein", "main dekh lunga yeh masla", "theek hai main dekh lunga",
            "mujhe call of duty pasand hai", "number ek pe meri family hai", "kya aap ka koi bhai hai?", "paise ka lalach nahi hai mujhe",
            "kutta mera favourite janwar hai", "mere ghar mein ek kutta hai", "gadha gaari dekhi aaj", "ullu raat ko jagta hai",
            "loan lena acha nahi hota", "mujhe bank se loan mila tha ghar ke liye", "inaam mila mujhe school mein", "lottery haram hai",
            "mujhe message mat karo please", "main report kar dungi agar aap ne yeh band na kiya", "main aap ko block kar dungi",
            "please mujhe tang na karein", "yeh baat theek nahi, izzat se baat karein", "mujhe dilchaspi nahi, shukriya",
        ])
        return t.format(n=n)
    t = pick([
        "میری تنخواہ {n} ہے", "میں نے {n} کا سوٹ لیا", "بجلی کا بل بہت زیادہ آیا", "آپ کا نام کیا ہے؟", "آپ کیا کام کرتے ہیں؟",
        "آپ کہاں سے ہیں؟", "مجھے گانے سننا پسند ہے", "میرا فون خراب ہے", "السلام علیکم کیسے ہیں آپ؟", "آپ سے مل کر خوشی ہوئی",
        "اپنی فیملی کے بارے میں بتائیں", "میں آپ سے متفق نہیں ہوں", "معاف کیجیے مجھے دلچسپی نہیں", "کل بات کرتے ہیں ان شاء اللہ",
        "میری عمر 27 سال ہے", "میٹنگ 5 بجے ہے", "امی ہسپتال میں ہیں دعا کریں", "میں اپنا خرچہ خود اٹھاتا ہوں", "آپ کی تعلیم کیا ہے؟",
        "میرے گھر میں ایک کتا ہے", "یہ فلم بکواس تھی", "میں نمبر کسی کو نہیں دیتی", "مہنگائی بہت بڑھ گئی ہے", "شب بخیر",
    ])
    return t.format(n=n)


# =================================================================================================================
# augmentation
# =================================================================================================================
EMOJI = ["😊", "😂", "🙏", "❤️", "😡", "🤔", "👍", "😘", "🔥", "😢"]
FILLERS_PRE = ["hi", "hello", "acha", "suno", "listen", "yaar", "ok", "assalam o alaikum", "dear", "btw", "aur haan", "waise"]
FILLERS_POST = ["ok?", "please", "na", "jaldi", "thanks", "?", "!!", "yaar", "bas", "ok", "😊"]


def typo(s: str) -> str:
    if len(s) < 6:
        return s
    i = R.randrange(1, len(s) - 1)
    op = R.random()
    if op < 0.33:
        return s[:i] + s[i + 1:]
    if op < 0.66:
        return s[:i] + s[i] + s[i:]
    return s[:i] + s[i + 1] + s[i] + s[i + 2:]


def augment(s: str) -> str:
    if R.random() < 0.25:
        s = pick(FILLERS_PRE) + (", " if R.random() < 0.5 else " ") + s
    if R.random() < 0.25:
        s = s + " " + pick(FILLERS_POST)
    if R.random() < 0.2:
        s = typo(s)
    if R.random() < 0.15:
        s = s.upper() if R.random() < 0.3 else s.capitalize()
    if R.random() < 0.12:
        s = s + " " + pick(EMOJI)
    if R.random() < 0.05:
        s = s.replace("a", "@", 1).replace("i", "1", 1)
    return s


def generate(n_total: int, seed: int) -> list[dict]:
    R.seed(seed)
    rows: list[dict] = []
    n_pos_each = int(n_total * 0.06)
    for lab, fn in POSITIVE.items():
        for _ in range(n_pos_each):
            rows.append({"text": augment(fn()), "labels": [lab]})
    # mixed messages: benign context + violation (teaches the model that one bad clause is enough)
    for _ in range(int(n_total * 0.06)):
        lab = pick(list(POSITIVE))
        txt = negative() + (". " if R.random() < 0.5 else " ") + POSITIVE[lab]()
        rows.append({"text": augment(txt), "labels": [lab]})
    # multi-label combos
    for _ in range(int(n_total * 0.02)):
        a, b = R.sample(list(POSITIVE), 2)
        rows.append({"text": augment(POSITIVE[a]() + " " + POSITIVE[b]()), "labels": sorted({a, b})})
    n_neg = n_total - len(rows)
    for _ in range(max(n_neg, int(n_total * 0.45))):
        txt = negative()
        if R.random() < 0.2:
            txt = txt + ". " + negative()
        rows.append({"text": augment(txt), "labels": []})
    R.shuffle(rows)
    # de-duplicate exact texts with conflicting labels: keep union of labels
    merged: dict[str, set] = {}
    for r in rows:
        merged.setdefault(r["text"], set()).update(r["labels"])
    return [{"text": t, "labels": sorted(l)} for t, l in merged.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="training/data")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()
    rows = generate(args.n, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_val = int(len(rows) * args.val_frac)
    for name, part in (("val.jsonl", rows[:n_val]), ("train.jsonl", rows[n_val:])):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {lab: sum(lab in r["labels"] for r in rows) for lab in LABELS}
    counts["clean"] = sum(not r["labels"] for r in rows)
    print(json.dumps({"total": len(rows), "val": n_val, "label_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
