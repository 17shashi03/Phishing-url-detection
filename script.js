const WORDS = ["login", "verify", "secure", "account", "update", "bank", "confirm", "signin", "password", "free", "kyc", "reward"];
const SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly", "rb.gy"];
const RISKY_ENDINGS = [".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".click", ".zip"];
const BRANDS = {
  google: ["google.com", "google.co.in"],
  paypal: ["paypal.com"],
  amazon: ["amazon.com", "amazon.in"],
  facebook: ["facebook.com"],
  instagram: ["instagram.com"],
  microsoft: ["microsoft.com"],
  apple: ["apple.com"],
  paytm: ["paytm.com"],
  flipkart: ["flipkart.com"],
  netflix: ["netflix.com"],
};

function belongsTo(host, domain) {
  return host === domain || host.endsWith("." + domain);
}

// Returns null for an invalid link, otherwise { level, score, reasons }
function analyse(text) {
  let raw = text.trim();
  if (!raw || /\s/.test(raw) || raw.length > 2000) return null;
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(raw)) raw = "https://" + raw;

  let url;
  try { url = new URL(raw); } catch { return null; }
  if (!["http:", "https:"].includes(url.protocol)) return null;

  const host = url.hostname.toLowerCase().replace(/\.$/, "");
  const isIp = /^\d{1,3}(\.\d{1,3}){3}$/.test(host) || host.startsWith("[");
  if (!isIp && !host.includes(".")) return null;

  let score = 0;
  const reasons = [];
  const flag = (points, reason) => { score += points; reasons.push(reason); };

  if (isIp) flag(50, "Uses an IP address instead of a website name");
  if (url.username || url.password) flag(50, "Has an @ trick that hides the real website");
  if (host.split(".").some((part) => part.startsWith("xn--"))) flag(35, "Uses look-alike (foreign) characters in the name");
  if (url.protocol === "http:") flag(15, "Does not use HTTPS");
  if (RISKY_ENDINGS.some((end) => host.endsWith(end))) flag(25, "Uses a domain ending often seen in scams");
  if (SHORTENERS.some((d) => belongsTo(host, d))) flag(30, "Shortened link hides the destination");
  if (!isIp && host.replace(/^www\./, "").split(".").length > 3) flag(20, "Has many subdomains");
  if ((host.match(/-/g) || []).length >= 2) flag(15, "Has several hyphens in the website name");
  if (raw.length > 75) flag(10, "Very long link");

  for (const [brand, domains] of Object.entries(BRANDS)) {
    const labels = host.split(/[.-]/);
    if (labels.includes(brand) && !domains.some((d) => belongsTo(host, d))) {
      flag(50, `Mentions "${brand}" but is not in this checker's list of its official sites`);
      break;
    }
  }

  const found = WORDS.filter((w) => (host + url.pathname + url.search).toLowerCase().includes(w));
  if (found.length) flag(Math.min(found.length * 15, 30), "Contains words scammers use: " + found.join(", "));

  score = Math.min(score, 100);
  const level = score >= 50 ? "phishing" : score >= 25 ? "suspicious" : "genuine";
  return { level, score, reasons };
}

if (typeof document !== "undefined") {
  const input = document.getElementById("url");
  const box = document.getElementById("result");
  const MESSAGES = {
    genuine: "✅ Looks GENUINE (no strong warning signs)",
    suspicious: "⚠️ SUSPICIOUS link. Verify before opening",
    phishing: "🚨 Likely a PHISHING (cyber attack) link. Do not open",
  };

  input.addEventListener("input", () => { box.hidden = true; });

  document.getElementById("form").addEventListener("submit", (event) => {
    event.preventDefault();
    const result = analyse(input.value);
    box.replaceChildren();
    box.className = result ? result.level : "error";
    box.textContent = result ? `${MESSAGES[result.level]} (risk score: ${result.score}/100)` : "Please paste a valid link.";
    if (result && result.reasons.length) {
      const list = document.createElement("ul");
      for (const reason of result.reasons) {
        const item = document.createElement("li");
        item.textContent = reason;
        list.appendChild(item);
      }
      box.appendChild(list);
    }
    box.hidden = false;
  });
}

if (typeof module !== "undefined") module.exports = { analyse };
