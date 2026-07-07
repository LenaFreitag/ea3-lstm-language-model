const fs = require("fs");
const path = require("path");

const INPUT_FILE = "raw/10kGermanNewsArticles/Articles.csv";
const OUTPUT_FILE = "data/corpus.txt";

const MAX_ARTICLES = 1000;
const MAX_WORDS = 20000;

// Optional: nur bestimmte Pfade verwenden.
// Für ersten Test null lassen.
// Beispiel: const PATH_FILTER = "Newsroom/Web";
const PATH_FILTERS = [
  "Newsroom/Web/Innovationen",
  "Newsroom/Web/ITBusiness",
  "Newsroom/Web/Telekommunikation",
  "Newsroom/Web/Telekommunikation/Handy/Android",
  "Newsroom/Web/Innovationen/Apple",
  "Newsroom/Web/Innovationen/Microsoft",
  "Newsroom/Wissenschaft/Technik"
];

function parseCsv(content) {
  const rows = [];
  let row = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < content.length; i++) {
    const char = content[i];
    const next = content[i + 1];

    if (char === '"' && next === '"') {
      current += '"';
      i++;
    } else if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === "," && !inQuotes) {
      row.push(current);
      current = "";
    } else if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && next === "\n") {
        i++;
      }

      row.push(current);

      if (row.some(value => value.trim() !== "")) {
        rows.push(row);
      }

      row = [];
      current = "";
    } else {
      current += char;
    }
  }

  if (current.length > 0 || row.length > 0) {
    row.push(current);
    rows.push(row);
  }

  return rows;
}

function decodeHtmlEntities(text) {
  return text
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, " und ")
    .replace(/&quot;/g, "\"")
    .replace(/&#34;/g, "\"")
    .replace(/&#39;/g, "'")
    .replace(/&auml;/g, "ä")
    .replace(/&ouml;/g, "ö")
    .replace(/&uuml;/g, "ü")
    .replace(/&Auml;/g, "Ä")
    .replace(/&Ouml;/g, "Ö")
    .replace(/&Uuml;/g, "Ü")
    .replace(/&szlig;/g, "ß");
}

function stripHtml(html) {
  return html
    // Skripte und Styles komplett entfernen
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")

    // Meta, Bilder, SVG, Formulare entfernen
    .replace(/<meta[\s\S]*?>/gi, " ")
    .replace(/<img[\s\S]*?>/gi, " ")
    .replace(/<svg[\s\S]*?<\/svg>/gi, " ")
    .replace(/<form[\s\S]*?<\/form>/gi, " ")

    // Block-Tags in Satz-/Absatzgrenzen umwandeln
    .replace(/<\/(p|h1|h2|h3|h4|h5|h6|li)>/gi, ". ")
    .replace(/<br\s*\/?>/gi, ". ")

    // Restliche Tags entfernen
    .replace(/<[^>]+>/g, " ");
}

function cleanText(text) {
  return decodeHtmlEntities(stripHtml(text))
    // URLs entfernen
    .replace(/https?:\/\/\S+/g, " ")
    .replace(/www\.\S+/g, " ")

    // E-Mail-Adressen entfernen
    .replace(/\S+@\S+\.\S+/g, " ")

    // technische Reste entfernen
    .replace(/\b(itemprop|itemscope|itemtype|content|href|target|onclick|class|span|div)\b/gi, " ")

    // Sonderzeichen reduzieren, Satzzeichen behalten
    .replace(/[^a-zA-ZäöüÄÖÜß0-9.,!?;:\-\s]/g, " ")

    // Mehrfachzeichen bereinigen
    .replace(/\s+/g, " ")
    .replace(/\s+([.,!?;:])/g, "$1")
    .trim();
}

function countWords(text) {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

function main() {
  const csv = fs.readFileSync(INPUT_FILE, "utf8");
  const rows = parseCsv(csv);

  const header = rows[0];
  const dataRows = rows.slice(1);

  const pathIndex = header.indexOf("Path");
  const titleIndex = header.indexOf("Title");
  const bodyIndex = header.indexOf("Body");

  if (pathIndex === -1 || titleIndex === -1 || bodyIndex === -1) {
    throw new Error("Die Spalten Path, Title und Body wurden nicht gefunden.");
  }

  const articles = [];

  for (const row of dataRows) {
    const articlePath = row[pathIndex] || "";
    const title = row[titleIndex] || "";
    const body = row[bodyIndex] || "";

    if (
      PATH_FILTERS.length > 0 &&
      !PATH_FILTERS.some(filter => articlePath.startsWith(filter))
    ) {
      continue;
    }

    const cleaned = cleanText(`${title}. ${body}`);

    // sehr kurze oder offensichtlich kaputte Texte überspringen
    if (countWords(cleaned) < 80) {
      continue;
    }

    // Newsletter-/Registrierungs-/Community-Hilfetexte optional überspringen
    const lower = cleaned.toLowerCase();

    if (
      lower.includes("newsletter-abonnement") ||
      lower.includes("direkt zur registrierung") ||
      lower.includes("passwort vergessen") ||
      lower.includes("google play store")
    ) {
      continue;
    }

    articles.push(cleaned);
  }

  let corpus = "";
  let usedArticles = 0;

  for (const article of articles) {
    if (usedArticles >= MAX_ARTICLES) {
      break;
    }

    const nextCorpus = `${corpus}\n\n${article}`.trim();

    if (countWords(nextCorpus) > MAX_WORDS) {
      break;
    }

    corpus = nextCorpus;
    usedArticles++;
  }

  fs.mkdirSync(path.dirname(OUTPUT_FILE), { recursive: true });
  fs.writeFileSync(OUTPUT_FILE, corpus, "utf8");

  console.log(`Artikel insgesamt nach Reinigung: ${articles.length}`);
  console.log(`Verwendete Artikel: ${usedArticles}`);
  console.log(`Wörter im Korpus: ${countWords(corpus)}`);
  console.log(`Ausgabe: ${OUTPUT_FILE}`);
}

main();