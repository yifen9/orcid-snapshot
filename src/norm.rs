use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;
use unicode_script::{Script, UnicodeScript};

fn strip(text: impl Iterator<Item = char>) -> String {
    let mut base = None;
    let mut out = String::new();
    for c in text {
        if !is_combining_mark(c) {
            base = Some(c.script());
            out.push(c);
        } else if !matches!(
            base,
            Some(
                Script::Latin | Script::Greek | Script::Cyrillic | Script::Arabic | Script::Hebrew
            )
        ) {
            out.push(c);
        }
    }
    out
}

pub fn norm(raw: &str) -> String {
    let stripped = strip(raw.nfkd());
    let folded = caseless::default_case_fold_str(&stripped);
    let composed: String = strip(folded.chars()).nfc().collect();
    let mut out = String::with_capacity(composed.len());
    let mut gap = false;
    for c in composed.chars() {
        let attached = is_combining_mark(c) && !gap && !out.is_empty();
        if c.is_alphanumeric() || attached {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(c);
        } else {
            gap = true;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::norm;

    #[test]
    fn folds_strips_and_collapses() {
        assert_eq!(
            norm("  Université  de Montréal (UdeM) "),
            "universite de montreal udem"
        );
        assert_eq!(
            norm("Technische Universität München"),
            "technische universitat munchen"
        );
        assert_eq!(norm("STRASSE Straße"), "strasse strasse");
        assert_eq!(norm("ＭＩＴ－Ｌｉｎｃｏｌｎ"), "mit lincoln");
        assert_eq!(norm("ﬁeld"), "field");
        assert_eq!(norm("ΣΊΣΥΦΟΣ σίσυφος"), "σισυφοσ σισυφοσ");
        assert_eq!(norm("東京大学・医学部"), "東京大学 医学部");
        assert_eq!(norm("İstanbul Üniversitesi"), "istanbul universitesi");
        assert_eq!(norm("Ко́смос"), "космос");
        assert_eq!(norm("a\u{00A0}b\tc--d"), "a b c d");
        assert_eq!(norm("½ ²"), "1 2 2");
        assert_eq!(norm("—"), "");
        assert_eq!(norm(""), "");
    }

    #[test]
    fn italian_grave_accents_are_stripped() {
        assert_eq!(norm("Università di Pisa"), "universita di pisa");
    }

    #[test]
    fn japanese_voiced_kana_keep_their_voicing_marks() {
        assert_eq!(norm("ガス"), "ガス");
        assert_eq!(norm("ｶﾞｽ"), "ガス");
        assert_eq!(norm("東京ガス株式会社"), "東京ガス株式会社");
        assert_eq!(norm("プラズマ・ガス"), "プラズマ ガス");
    }

    #[test]
    fn devanagari_keeps_vowel_signs_and_viramas() {
        assert_eq!(norm("भारतीय रेल"), "भारतीय रेल");
        assert_eq!(
            norm("भारतीय प्रौद्योगिकी संस्थान, दिल्ली"),
            "भारतीय प्रौद्योगिकी संस्थान दिल्ली"
        );
    }

    #[test]
    fn arabic_hamza_and_madda_are_stripped() {
        assert_eq!(norm("آباد"), norm("اباد"));
        assert_eq!(norm("آباد"), "اباد");
        assert_eq!(norm("أحمد إبراهيم"), "احمد ابراهيم");
        assert_eq!(norm("مُحَمَّد"), "محمد");
    }

    #[test]
    fn hebrew_points_are_stripped() {
        assert_eq!(norm("יְרוּשָׁלַיִם"), "ירושלים");
        assert_eq!(norm("אוּנִיבֶרְסִיטָה"), norm("אוניברסיטה"));
    }

    #[test]
    fn thai_keeps_its_vowel_marks() {
        assert_eq!(norm("มหาวิทยาลัย"), "มหาวิทยาลัย");
    }

    #[test]
    fn vietnamese_stacked_marks_are_stripped() {
        assert_eq!(norm("Đại học Quốc gia Hà Nội"), "đai hoc quoc gia ha noi");
        assert_eq!(norm("Trường Đại học Bách khoa"), "truong đai hoc bach khoa");
    }
}
