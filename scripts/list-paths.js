const fs = require("fs");

const INPUT_FILE = "raw/10kGermanNewsArticles/Articles.csv";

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

function cleanHeaderName(name) {
  return name.replace(/^\uFEFF/, "").trim();
}

const csv = fs.readFileSync(INPUT_FILE, "utf8");
const rows = parseCsv(csv);

console.log("Zeilen gelesen:", rows.length);

if (rows.length === 0) {
  throw new Error("Keine CSV-Zeilen gelesen.");
}

const header = rows[0].map(cleanHeaderName);
console.log("Header:", header);

const pathIndex = header.indexOf("Path");
console.log("Path-Index:", pathIndex);

if (pathIndex === -1) {
  throw new Error("Spalte Path wurde nicht gefunden.");
}

const counts = {};

for (const row of rows.slice(1)) {
  const articlePath = (row[pathIndex] || "").trim();

  if (!articlePath) {
    continue;
  }

  counts[articlePath] = (counts[articlePath] || 0) + 1;
}

const sortedPaths = Object.entries(counts)
  .sort((a, b) => b[1] - a[1]);

console.log("Anzahl unterschiedlicher Pfade:", sortedPaths.length);

if (sortedPaths.length === 0) {
  console.log("Keine Pfade gefunden. Beispiel-Zeilen:");
  console.log(rows.slice(0, 5));
} else {
  sortedPaths.slice(0, 100).forEach(([articlePath, count]) => {
    console.log(`${count} | ${articlePath}`);
  });
}