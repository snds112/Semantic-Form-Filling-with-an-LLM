"""
profile_generator.py
--------------------
Generates realistic synthetic profiles for filling Algerian government forms.
Every text field has both a French (or Latin) version and an Arabic counterpart.

Faker handles names, dates, emails. Algeria-specific fields (NIN, phone,
postal code, addresses, professions …) are generated from curated lists
or regex-driven patterns, all with parallel AR/FR values.

Install:
    pip install faker

Usage:
    python profile_generator.py                  # print 1 profile as JSON
    python profile_generator.py 20               # save 20 profiles → profiles.json
    python profile_generator.py 20 out.json      # explicit output path
"""

import re
import sys
import json
import random
import string
from faker import Faker

# ── Setup ─────────────────────────────────────────────────────────────────────

fake_fr = Faker("fr_FR")
Faker.seed(42)
random.seed(42)

# ── Reference data ────────────────────────────────────────────────────────────

WILAYAS = [
    ("01", "Adrar",      "أدرار"),
    ("06", "Béjaïa",     "بجاية"),
    ("09", "Blida",      "البليدة"),
    ("16", "Alger",      "الجزائر"),
    ("19", "Sétif",      "سطيف"),
    ("23", "Annaba",     "عنابة"),
    ("25", "Constantine","قسنطينة"),
    ("31", "Oran",       "وهران"),
    ("35", "Boumerdès",  "بومرداس"),
    ("38", "Tissemsilt", "تيسمسيلت"),
]

# Parallel name lists — same index = same person in both scripts
AR_FIRST_NAMES_M = [
    "يوسف","أمين","كريم","رضا","إسلام",
    "محمد","عبد الرحمن","أيوب","بلال","نور الدين",
    "زكريا","علي","حمزة","سامي","فارس",
]
FR_FIRST_NAMES_M = [
    "Youcef","Amine","Karim","Rédha","Islam",
    "Mohamed","Abderrahmane","Ayoub","Bilal","Nour Eddine",
    "Zakaria","Ali","Hamza","Sami","Fares",
]
AR_FIRST_NAMES_F = [
    "أمينة","سارة","ياسمين","نور","ريم",
    "فاطمة","لينا","إيمان","سلمى","هاجر",
    "نسرين","خديجة","منى","وفاء","رنا",
]
FR_FIRST_NAMES_F = [
    "Amina","Sara","Yasmine","Nour","Rim",
    "Fatima","Lina","Iman","Selma","Hadjer",
    "Nesrine","Khadidja","Mona","Wafaa","Rana",
]
AR_LAST_NAMES = [
    "بن علي","بوعلام","حمدي","زروق","مناماني",
    "بلقاسم","عباد","لعمور","بن يوسف","قاسمي",
    "بوزيد","بوخالفة","فرحات","بن عمر","خالدي",
]
FR_LAST_NAMES = [
    "Ben Ali","Boualam","Hamdi","Zerrouk","Manamani",
    "Belkacem","Abbad","Lamour","Ben Youssef","Kassimi",
    "Bouzid","Boukhalfa","Farhat","Ben Omar","Khalidi",
]

# Street types — parallel FR/AR
STREET_TYPES_FR = ["Rue","Avenue","Boulevard","Cité","Allée","Impasse","Chemin","Route"]
STREET_TYPES_AR = ["شارع","شارع","شارع","حي","زقاق","طريق مسدود","طريق","طريق"]

# Street names — parallel FR/AR
STREET_NAMES = [
    ("des Martyrs",         "الشهداء"),
    ("de l'Indépendance",   "الاستقلال"),
    ("du 1er Novembre",     "أول نوفمبر"),
    ("Larbi Ben M'hidi",    "العربي بن مهيدي"),
    ("Didouche Mourad",     "ديدوش مراد"),
    ("des Frères",          "الإخوة"),
    ("de la Paix",          "السلام"),
    ("du Peuple",           "الشعب"),
    ("de la Liberté",       "الحرية"),
    ("Abane Ramdane",       "عبان رمضان"),
    ("Ben Badis",           "ابن باديس"),
    ("de la République",    "الجمهورية"),
    ("Krim Belkacem",       "كريم بلقاسم"),
    ("de la Révolution",    "الثورة"),
    ("Colonel Amirouche",   "العقيد اميروش"),
]

# Communes — parallel FR/AR (a sample; enough variety for 20+ forms)
COMMUNES = [
    ("Béjaïa",          "بجاية"),
    ("Tizi Ouzou",      "تيزي وزو"),
    ("Sétif",           "سطيف"),
    ("Annaba",          "عنابة"),
    ("Constantine",     "قسنطينة"),
    ("Oran",            "وهران"),
    ("Blida",           "البليدة"),
    ("Boumerdès",       "بومرداس"),
    ("Alger Centre",    "الجزائر الوسطى"),
    ("Bordj Bou Arréridj", "برج بوعريريج"),
    ("Jijel",           "جيجل"),
    ("Skikda",          "سكيكدة"),
    ("Médéa",           "المدية"),
    ("Chlef",           "الشلف"),
    ("Mostaganem",      "مستغانم"),
]

# Professions — parallel FR/AR
PROFESSIONS = [
    ("Enseignant(e)",           "أستاذ/أستاذة"),
    ("Médecin",                 "طبيب/طبيبة"),
    ("Ingénieur(e)",            "مهندس/مهندسة"),
    ("Infirmier(ère)",          "ممرض/ممرضة"),
    ("Comptable",               "محاسب/محاسبة"),
    ("Avocat(e)",               "محامي/محامية"),
    ("Architecte",              "مهندس معماري"),
    ("Commerçant(e)",           "تاجر/تاجرة"),
    ("Agriculteur/Agricultrice","فلاح/فلاحة"),
    ("Fonctionnaire",           "موظف/موظفة"),
    ("Technicien(ne)",          "تقني/تقنية"),
    ("Étudiant(e)",             "طالب/طالبة"),
    ("Pharmacien(ne)",          "صيدلاني/صيدلانية"),
    ("Journaliste",             "صحفي/صحفية"),
    ("Chef de projet",          "مدير مشروع"),
]

# Employers — parallel FR/AR
EMPLOYERS = [
    ("Sonelgaz",                    "سونلغاز"),
    ("Sonatrach",                   "سوناطراك"),
    ("Ministère de l'Éducation",    "وزارة التربية الوطنية"),
    ("CHU de Béjaïa",               "المستشفى الجامعي بجاية"),
    ("Université de Béjaïa",        "جامعة بجاية"),
    ("Algérie Télécom",             "اتصالات الجزائر"),
    ("APC de Béjaïa",               "بلدية بجاية"),
    ("Cevital",                      "سيفيتال"),
    ("Air Algérie",                  "الخطوط الجوية الجزائرية"),
    ("Banque Nationale d'Algérie",   "البنك الوطني الجزائري"),
]

SITUATION_FAMILIALE = [
    ("Célibataire",  "أعزب/عزباء"),
    ("Marié(e)",     "متزوج/متزوجة"),
    ("Divorcé(e)",   "مطلق/مطلقة"),
    ("Veuf/Veuve",   "أرمل/أرملة"),
]

# ── Generators ────────────────────────────────────────────────────────────────

def gen_street() -> tuple[str, str]:
    """Return (address_fr, address_ar) using real Algerian street naming."""
    stype_idx = random.randint(0, len(STREET_TYPES_FR) - 1)
    stype_fr = STREET_TYPES_FR[stype_idx]
    stype_ar = STREET_TYPES_AR[stype_idx]
    sname_fr, sname_ar = random.choice(STREET_NAMES)
    number = random.randint(1, 150)
    return (
        f"{number}, {stype_fr} {sname_fr}",
        f"{number}، {stype_ar} {sname_ar}",
    )


def gen_national_id() -> str:
    """Algerian NIN: 18 digits. Pattern: sex+YY+MM+wilaya+commune+seq+key."""
    sex     = random.choice(["1", "2"])
    year    = str(random.randint(70, 99))
    month   = str(random.randint(1, 12)).zfill(2)
    wilaya  = random.choice(WILAYAS)[0].zfill(2)
    commune = str(random.randint(1, 20)).zfill(3)
    seq     = str(random.randint(1, 9999)).zfill(4)
    key     = str(random.randint(10, 99))
    return f"{sex}{year}{month}{wilaya}{commune}{seq}{key}"


def gen_passport_number() -> str:
    """2 uppercase letters + 7 digits. e.g. AB1234567"""
    return (
        "".join(random.choices(string.ascii_uppercase, k=2))
        + "".join(random.choices(string.digits, k=7))
    )


def gen_phone_dz() -> str:
    """Algerian mobile: 05/06/07 + 8 digits."""
    return random.choice(["05", "06", "07"]) + "".join(random.choices(string.digits, k=8))


def gen_postal_code_dz() -> str:
    """5-digit Algerian postal code; first 2 digits = wilaya number."""
    return f"{random.randint(1, 48):02d}{random.randint(0, 999):03d}"


def gen_registration_number() -> str:
    """Algerian vehicle registration: NNN-NNN-NN."""
    return (
        "".join(random.choices(string.digits, k=3)) + "-"
        + "".join(random.choices(string.digits, k=3)) + "-"
        + "".join(random.choices(string.digits, k=2))
    )


def gen_date_ar(date_str: str) -> str:
    """
    Convert a DD/MM/YYYY date string to Arabic-script Eastern Arabic numerals.
    Arabic forms often print dates using ٠١٢٣٤٥٦٧٨٩ instead of 0-9.
    """
    eastern = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    return date_str.translate(eastern)


# ── Profile builder ───────────────────────────────────────────────────────────

def generate_profile(user_id: int = 1) -> dict:
    """
    Build one complete bilingual (FR + AR) profile.
    Every field that carries meaningful text has a *_ar counterpart.
    Numeric/document fields (phone, NIN, postal code…) are script-neutral
    and shared by both languages.
    """
    gender = random.choice(["M", "F"])
    name_idx = random.randint(0, len(AR_LAST_NAMES) - 1)

    # Names
    if gender == "M":
        prenom_ar = AR_FIRST_NAMES_M[name_idx % len(AR_FIRST_NAMES_M)]
        prenom_fr = FR_FIRST_NAMES_M[name_idx % len(FR_FIRST_NAMES_M)]
    else:
        prenom_ar = AR_FIRST_NAMES_F[name_idx % len(AR_FIRST_NAMES_F)]
        prenom_fr = FR_FIRST_NAMES_F[name_idx % len(FR_FIRST_NAMES_F)]

    nom_ar = AR_LAST_NAMES[name_idx]
    nom_fr = FR_LAST_NAMES[name_idx]

    # Location
    wilaya_code, wilaya_fr, wilaya_ar = random.choice(WILAYAS)
    commune_fr, commune_ar            = random.choice(COMMUNES)
    adresse_fr,  adresse_ar           = gen_street()

    # Dates
    dob = fake_fr.date_of_birth(minimum_age=18, maximum_age=65)
    dod = fake_fr.date_this_decade()
    dob_str = dob.strftime("%d/%m/%Y")
    dod_str = dod.strftime("%d/%m/%Y")
    exp_str = dod.replace(year=dod.year + 10).strftime("%d/%m/%Y")

    # Profession / employer / situation
    prof_fr,  prof_ar  = random.choice(PROFESSIONS)
    empl_fr,  empl_ar  = random.choice(EMPLOYERS)
    situ_fr,  situ_ar  = random.choice(SITUATION_FAMILIALE)

    p = f"user{user_id}"

    return {
        # ── Identity ──────────────────────────────────────────────────────
        f"{p}_nom":                 nom_fr,
        f"{p}_nom_ar":              nom_ar,
        f"{p}_prenom":              prenom_fr,
        f"{p}_prenom_ar":           prenom_ar,
        f"{p}_nom_complet":         f"{prenom_fr} {nom_fr}",
        f"{p}_nom_complet_ar":      f"{prenom_ar} {nom_ar}",
        f"{p}_sexe":                "Masculin" if gender == "M" else "Féminin",
        f"{p}_sexe_ar":             "ذكر" if gender == "M" else "أنثى",
        f"{p}_nationalite":         "Algérienne",
        f"{p}_nationalite_ar":      "جزائرية",
        f"{p}_pays_naissance":
                "Algérie",

        # ── Dates (shared numerals; Arabic variant uses Eastern digits) ───
        f"{p}_date_naissance":      dob_str,
        f"{p}_date_naissance_ar":   gen_date_ar(dob_str),
        f"{p}_annee_naissance":     str(dob.year),
        f"{p}_annee_naissance_ar":  gen_date_ar(str(dob.year)),
        f"{p}_date_delivrance":     dod_str,
        f"{p}_date_delivrance_ar":  gen_date_ar(dod_str),
        f"{p}_date_expiration":     exp_str,
        f"{p}_date_expiration_ar":  gen_date_ar(exp_str),

        # ── Birth / origin place ──────────────────────────────────────────
        f"{p}_lieu_naissance":      wilaya_fr,
        f"{p}_lieu_naissance_ar":   wilaya_ar,
        f"{p}_wilaya":              wilaya_fr,
        f"{p}_wilaya_ar":           wilaya_ar,
        f"{p}_code_wilaya":         wilaya_code,   # numeric, shared

        # ── Address ───────────────────────────────────────────────────────
        f"{p}_adresse":             adresse_fr,
        f"{p}_adresse_ar":          adresse_ar,
        f"{p}_commune":             commune_fr,
        f"{p}_commune_ar":          commune_ar,
        f"{p}_code_postal":         gen_postal_code_dz(),   # numeric, shared

        # ── Contact (script-neutral) ───────────────────────────────────────
        f"{p}_telephone":           gen_phone_dz(),
        f"{p}_telephone2":          gen_phone_dz(),
        f"{p}_email":               fake_fr.email(),

        # ── Documents (script-neutral) ────────────────────────────────────
        f"{p}_nin":                 gen_national_id(),
        f"{p}_num_passeport":       gen_passport_number(),
        f"{p}_num_permis":          gen_passport_number(),
        f"{p}_num_immatriculation": gen_registration_number(),

        # ── Profession ────────────────────────────────────────────────────
        f"{p}_profession":          prof_fr,
        f"{p}_profession_ar":       prof_ar,
        f"{p}_employeur":           empl_fr,
        f"{p}_employeur_ar":        empl_ar,

        # ── Situation familiale ───────────────────────────────────────────
        f"{p}_situation_familiale":    situ_fr,
        f"{p}_situation_familiale_ar": situ_ar,
        f"{p}_num_enfants":            str(random.randint(0, 5)),   # numeric, shared
    }


# ── Fill helper ───────────────────────────────────────────────────────────────

def fill_form(tagged_text: str, profile: dict) -> str:
    """
    Replace every [tag] in tagged_text with the matching value from profile.
    Unknown tags are left as-is so the caller can detect and prompt for them.
    """
    def replacer(match):
        key = match.group(1)
        return profile.get(key, match.group(0))
    return re.sub(r"\[([^\]]+)\]", replacer, tagged_text)


def generate_profiles(n: int) -> list[dict]:
    return [generate_profile(user_id=i + 1) for i in range(n)]


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    n        = int(sys.argv[1])      if len(sys.argv) > 1 else 1
    out_path = sys.argv[2]           if len(sys.argv) > 2 else "profiles.json"

    profiles = generate_profiles(n)

    if n == 1:
        print(json.dumps(profiles[0], ensure_ascii=False, indent=2))
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(profiles, f, ensure_ascii=False, indent=2)
        print(f"✓ {n} profiles written to {out_path}")

    # ── Demo fill ─────────────────────────────────────────────────────────
    print("\n── Fill demo (Arabic form) ──────────────────────────────────")
    sample = (
        "الاسم الكامل: [user1_nom_complet_ar]\n"
        "الجنس: [user1_sexe_ar]\n"
        "تاريخ الميلاد: [user1_date_naissance_ar]\n"
        "مكان الميلاد: [user1_lieu_naissance_ar]\n"
        "العنوان: [user1_adresse_ar]\n"
        "البلدية: [user1_commune_ar]\n"
        "الولاية: [user1_wilaya_ar]\n"
        "رقم الهاتف: [user1_telephone]\n"
        "رقم التعريف الوطني: [user1_nin]\n"
        "المهنة: [user1_profession_ar]\n"
        "جهة العمل: [user1_employeur_ar]\n"
        "الوضعية العائلية: [user1_situation_familiale_ar]\n"
    )
    print(fill_form(sample, profiles[0]))

    print("\n── Fill demo (French form) ──────────────────────────────────")
    sample_fr = (
        "Nom complet : [user1_nom_complet]\n"
        "Sexe : [user1_sexe]\n"
        "Date de naissance : [user1_date_naissance]\n"
        "Lieu de naissance : [user1_lieu_naissance]\n"
        "Adresse : [user1_adresse]\n"
        "Commune : [user1_commune]\n"
        "Wilaya : [user1_wilaya]\n"
        "Téléphone : [user1_telephone]\n"
        "NIN : [user1_nin]\n"
        "Profession : [user1_profession]\n"
        "Employeur : [user1_employeur]\n"
        "Situation familiale : [user1_situation_familiale]\n"
    )
    print(fill_form(sample_fr, profiles[0]))
