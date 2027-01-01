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
  const button = document.querySelector("button");
  const MESSAGES = {
    genuine: "✅ Looks GENUINE",
    suspicious: "⚠️ SUSPICIOUS link. Verify before opening",
    phishing: "🚨 Likely a PHISHING (cyber attack) link. Do not open",
  };

  function show(type, text, reasons = []) {
    box.replaceChildren();
    box.className = type;
    box.textContent = text;
    if (reasons.length) {
      const list = document.createElement("ul");
      for (const reason of reasons) {
        const item = document.createElement("li");
        item.textContent = reason;
        list.appendChild(item);
      }
      box.appendChild(list);
    }
    box.hidden = false;
  }

  // Ask the Python model. Returns null when it is not running (for example on GitHub Pages).
  async function askModel(link) {
    try {
      const response = await fetch("check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: link }),
      });
      const data = await response.json();
      return data.result || data.error ? data : null;
    } catch {
      return null;
    }
  }

  input.addEventListener("input", () => { box.hidden = true; });

  document.getElementById("form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const link = input.value;
    const rules = analyse(link);
    if (!rules) return show("error", "Please paste a valid link.");

    button.disabled = true;
    const model = await askModel(link);
    button.disabled = false;

    if (model && model.error) show("error", model.error);
    else if (model) show(model.result, `${MESSAGES[model.result]} (ML model, phishing score: ${model.score}%)`);
    else show(rules.level, `${MESSAGES[rules.level]} (rule check, risk score: ${rules.score}/100)`, rules.reasons);
  });
}

if (typeof module !== "undefined") module.exports = { analyse };
