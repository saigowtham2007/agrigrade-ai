import React, { createContext, useCallback, useContext, useState } from "react";
import en from "./en.json";
import hi from "./hi.json";
import ta from "./ta.json";

const DICTIONARIES = { en, hi, ta };

export const LANGUAGES = [
  { code: "en", label: "EN", nativeName: "English" },
  { code: "hi", label: "हि", nativeName: "हिन्दी" },
  { code: "ta", label: "த", nativeName: "தமிழ்" },
];

const LanguageContext = createContext({
  lang: "en",
  setLang: () => {},
  t: (key) => key,
});

function lookupKey(obj, path) {
  return path.split(".").reduce((acc, part) => (acc ? acc[part] : undefined), obj);
}

export function LanguageProvider({ children }) {
  const [lang, setLangState] = useState(() => {
    try {
      const saved = localStorage.getItem("agrigrade_lang");
      return saved && DICTIONARIES[saved] ? saved : "en";
    } catch {
      return "en";
    }
  });

  const setLang = useCallback((nextLang) => {
    if (!DICTIONARIES[nextLang]) return;
    setLangState(nextLang);
    try {
      localStorage.setItem("agrigrade_lang", nextLang);
    } catch {
      // Ignore storage failures in restricted browsers
    }
  }, []);

  const t = useCallback(
    (key, vars = null) => {
      const dict = DICTIONARIES[lang] || DICTIONARIES.en;
      let val = lookupKey(dict, key);
      if (val === undefined) {
        val = lookupKey(DICTIONARIES.en, key);
      }
      if (typeof val !== "string") return key;
      if (!vars) return val;
      return Object.entries(vars).reduce(
        (str, [k, v]) => str.replaceAll(`{{${k}}}`, String(v)),
        val
      );
    },
    [lang]
  );

  return (
    <LanguageContext.Provider value={{ lang, setLang, t }}>
      {children}
    </LanguageContext.Provider>
  );
}

export function useI18n() {
  return useContext(LanguageContext);
}
