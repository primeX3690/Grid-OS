// Shell-level localisation for the operator dashboard: locale dictionaries, text direction, and currency/number formatting.
// Scope (stated, not hidden): the SHELL (header, demo bar, locale switch) and money/number formatting are localised and tested;
// the engineering panels keep their English labels and units until a reviewed translation exists. Arabic switches the page to RTL.
export type Locale = "en" | "ar" | "fr" | "es" | "hi";
export const LOCALES: Locale[] = ["en", "ar", "fr", "es", "hi"];
export const CURRENCIES = ["USD", "EUR", "AED", "SAR", "INR"] as const;
export type Currency = (typeof CURRENCIES)[number];

export const MESSAGES = {
  en: { demoMode: "Demo mode", play: "▶ play 6 acts", pick: "Pick an act: the matching dashboard panel lights up, in the same order as the video.", layers: "L1 Twin · L2 Mesh · L3 Packets · L4 AI · L5 Intelligence", language: "Language", currency: "Currency", classical: "classical", pqc: "PQC active" },
  ar: { demoMode: "وضع العرض", play: "▶ تشغيل ٦ مشاهد", pick: "اختر مشهداً: تُضاء لوحة التحكم المقابلة بالترتيب نفسه الموجود في الفيديو.", layers: "ط١ التوأم · ط٢ الشبكة · ط٣ الحزم · ط٤ الذكاء · ط٥ الاستخبارات", language: "اللغة", currency: "العملة", classical: "تقليدي", pqc: "تشفير ما بعد الكم مفعّل" },
  fr: { demoMode: "Mode démo", play: "▶ lancer les 6 actes", pick: "Choisissez un acte : le panneau correspondant s'allume, dans le même ordre que la vidéo.", layers: "C1 Jumeau · C2 Maillage · C3 Paquets · C4 IA · C5 Intelligence", language: "Langue", currency: "Devise", classical: "classique", pqc: "PQC actif" },
  es: { demoMode: "Modo demo", play: "▶ reproducir 6 actos", pick: "Elija un acto: se ilumina el panel correspondiente, en el mismo orden que el vídeo.", layers: "C1 Gemelo · C2 Malla · C3 Paquetes · C4 IA · C5 Inteligencia", language: "Idioma", currency: "Moneda", classical: "clásico", pqc: "PQC activo" },
  hi: { demoMode: "डेमो मोड", play: "▶ 6 अंक चलाएँ", pick: "एक अंक चुनें: वीडियो के क्रम में संबंधित डैशबोर्ड पैनल जल उठेगा।", layers: "L1 ट्विन · L2 मेश · L3 पैकेट · L4 एआई · L5 इंटेलिजेंस", language: "भाषा", currency: "मुद्रा", classical: "क्लासिकल", pqc: "PQC सक्रिय" },
} as const satisfies Record<Locale, Record<string, string>>;
export type MessageKey = keyof (typeof MESSAGES)["en"];

const BCP47: Record<Locale, string> = { en: "en-US", ar: "ar-AE", fr: "fr-FR", es: "es-ES", hi: "hi-IN" };
export const dirFor = (l: Locale): "ltr" | "rtl" => (l === "ar" ? "rtl" : "ltr");
export const t = (l: Locale, k: MessageKey): string => MESSAGES[l]?.[k] ?? MESSAGES.en[k];

export function formatMoney(amount: number, currency: Currency, locale: Locale): string {
  return new Intl.NumberFormat(BCP47[locale], { style: "currency", currency, maximumFractionDigits: 2 }).format(amount);
}
export function formatNumber(x: number, locale: Locale, digits = 2): string {
  return new Intl.NumberFormat(BCP47[locale], { maximumFractionDigits: digits }).format(x);
}
export function applyLocale(l: Locale, doc: Document = document): void {
  doc.documentElement.lang = l; doc.documentElement.dir = dirFor(l); setActiveLocale(l);
}
export function parseLocale(x: string | null | undefined): Locale {
  return (LOCALES as string[]).includes(x ?? "") ? (x as Locale) : "en";
}

// Engineering-panel text (titles, chart labels, table headers, buttons) for Arabic and French. Keys are the exact English strings used in the panels, so a missing translation falls
// back to English and a test fails if a key no longer exists in the source. Technical terms were chosen for operators; a native-speaker engineering review is still required before release.
export const PANEL_TEXT: Record<"ar" | "fr", Record<string, string>> = {
  ar: {
    "Autonomous black start": "إعادة التشغيل الذاتي بعد الانقطاع الكلي (Black Start)",
    "Coupled grid — frequency twin ↔ IEEE-30 power flow": "الشبكة المقترنة — التوأم الترددي ↔ سريان القدرة IEEE-30",
    "Cross-border energy packets (50↔60 Hz via HVDC)": "حزم الطاقة العابرة للحدود (50↔60 هرتز عبر HVDC)",
    "Cyber / EMP / partition resilience (DAG mesh)": "المرونة ضد الهجمات السيبرانية والنبضة الكهرومغناطيسية وانقسام الشبكة (شبكة DAG)",
    "Meter communications under loss": "اتصالات العدادات عند فقدان الحزم",
    "Regulatory sandbox — same incident, each national grid code": "بيئة تنظيمية تجريبية — الحادث نفسه وفق مدوّنة الشبكة لكل دولة",
    "Synthetic inertia — loss of 40 MW unit": "العطالة الاصطناعية — فقدان وحدة بقدرة 40 ميغاواط",
    "Total network outage — autonomous edge": "انقطاع كلي للشبكة — الحافة المستقلة",
    "DC voltage through an AC dip": "جهد التيار المستمر أثناء هبوط جهد التيار المتردد",
    "HVDC link power through a DC fault": "قدرة وصلة HVDC أثناء عطل في التيار المستمر",
    "area-2 frequency": "تردد المنطقة 2",
    "black start": "إعادة التشغيل الذاتي",
    "bus voltages": "جهود العُقد",
    "coupled frequency": "التردد المقترن",
    "exchange latency": "زمن تأخر التبادل",
    "frequency after unit loss": "التردد بعد فقدان الوحدة",
    "frequency during network outage": "التردد أثناء انقطاع الشبكة",
    "frequency with and without UFLS": "التردد مع فصل الأحمال بالتردد المنخفض وبدونه",
    "line loading with GRID-OS": "تحميل الخطوط مع GRID-OS",
    "line loading": "تحميل الخطوط",
    "line loading, no automation": "تحميل الخطوط، بلا أتمتة",
    "live frequency": "التردد الحي",
    "minimum bus voltage": "أدنى جهد للعقدة",
    "sign in": "تسجيل الدخول",
    "sign out": "تسجيل الخروج",
    "validate": "تحقق",
    "inject event…": "حقن حدث…",
    "Grid code": "مدوّنة الشبكة",
    "RoCoF": "معدل تغير التردد (RoCoF)",
    "data ramp alone: UFLS MW": "المنحدر البياني وحده: ميغاواط فصل أحمال",
    "max dev": "أقصى انحراف",
    "nadir": "أدنى تردد (nadir)",
    "result": "النتيجة",
    "turbine lag (s)": "تأخر التوربين (ث)",
    "unit loss, none: UFLS MW": "فقدان وحدة، بلا تحكم: ميغاواط فصل أحمال",
    "down": "متوقف",
  },
  fr: {
    "Autonomous black start": "Redémarrage autonome (black start)",
    "Coupled grid — frequency twin ↔ IEEE-30 power flow": "Réseau couplé — jumeau fréquentiel ↔ répartition de charge IEEE-30",
    "Cross-border energy packets (50↔60 Hz via HVDC)": "Paquets d'énergie transfrontaliers (50↔60 Hz via HVDC)",
    "Cyber / EMP / partition resilience (DAG mesh)": "Résilience cyber / IEM / partition (maillage DAG)",
    "Meter communications under loss": "Communications des compteurs en cas de pertes",
    "Regulatory sandbox — same incident, each national grid code": "Bac à sable réglementaire — même incident, chaque code de réseau national",
    "Synthetic inertia — loss of 40 MW unit": "Inertie synthétique — perte d'un groupe de 40 MW",
    "Total network outage — autonomous edge": "Panne totale du réseau — edge autonome",
    "DC voltage through an AC dip": "Tension continue pendant un creux alternatif",
    "HVDC link power through a DC fault": "Puissance de la liaison HVDC pendant un défaut continu",
    "area-2 frequency": "fréquence zone 2",
    "black start": "black start",
    "bus voltages": "tensions des jeux de barres",
    "coupled frequency": "fréquence couplée",
    "exchange latency": "latence d'échange",
    "frequency after unit loss": "fréquence après perte de groupe",
    "frequency during network outage": "fréquence pendant la panne du réseau",
    "frequency with and without UFLS": "fréquence avec et sans délestage fréquencemétrique",
    "line loading with GRID-OS": "charge des lignes avec GRID-OS",
    "line loading": "charge des lignes",
    "line loading, no automation": "charge des lignes, sans automatisation",
    "live frequency": "fréquence en direct",
    "minimum bus voltage": "tension minimale de jeu de barres",
    "sign in": "connexion",
    "sign out": "déconnexion",
    "validate": "valider",
    "inject event…": "injecter un événement…",
    "Grid code": "Code de réseau",
    "RoCoF": "RoCoF (taux de variation de fréquence)",
    "data ramp alone: UFLS MW": "rampe seule : MW de délestage",
    "max dev": "écart max",
    "nadir": "minimum (nadir)",
    "result": "résultat",
    "turbine lag (s)": "retard turbine (s)",
    "unit loss, none: UFLS MW": "perte de groupe, sans contrôle : MW de délestage",
    "down": "hors service",
  },
};
let activeLocale: Locale = "en";
export const setActiveLocale = (l: Locale): void => { activeLocale = l; };
export const tx = (s: string): string => (activeLocale === "ar" || activeLocale === "fr" ? PANEL_TEXT[activeLocale][s] ?? s : s);
