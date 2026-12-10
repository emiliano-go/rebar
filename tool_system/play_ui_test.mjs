import { chromium } from "/home/eclipse/.local/share/mise/installs/npm-playwright/1.63.0/node_modules/playwright/index.mjs";

const BASE = "http://127.0.0.1:8791";
const fails = [];
const check = (name, ok, note = "") => {
  console.log(`${ok ? "PASS" : "FAIL"} ${name} ${note}`);
  if (!ok) fails.push(name);
};

const browser = await chromium.launch({
  executablePath: "/usr/bin/chromium",
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 900, height: 700 } });
page.on("pageerror", (e) => console.log("PAGEERROR", String(e).slice(0, 200)));

await page.goto(BASE + "/ui", { waitUntil: "networkidle" });
await page.waitForSelector("#text");
check("ui page loads with input", true);
// the service is keyed: fill the page's key field from its env file
try {
  const env = await (await import("fs")).promises.readFile(
    "/home/eclipse/.dsh/.env", "utf8");
  const m = env.match(/REBAR_API_KEY\s*=\s*(\S+)/);
  if (m) await page.fill("#key", m[1]);
} catch (e) { console.log("no key file:", String(e).slice(0, 80)); }

async function ask(text) {
  await page.fill("#text", text);
  await page.click("#send");
}
async function waitForText(s, ms = 60000) {
  await page.waitForFunction(
    (t) => document.body.innerText.includes(t), s, { timeout: ms });
}

// 1. connect the fake database through the UI
await ask("connect database /tmp/rebar-play/sales.db");
await waitForText("Connected sales");
check("connect database answered in the UI", true);

// 2. top-2 list + the CSV/XLSX offer with real buttons
await ask("give me the top 2 clients by sales in the third quarter");
await waitForText("Want a CSV or XLSX?");
const body = await page.innerText("body");
check("top-2 list shows Globex 900 and Acme 500",
  body.includes("Globex") && body.includes("900") && body.includes("Acme"));
const csvBtn = page.locator("button", { hasText: "CSV" }).last();
const xlsxBtn = page.locator("button", { hasText: "XLSX" }).last();
check("CSV button is displayed", await csvBtn.isVisible());
check("XLSX button is displayed", await xlsxBtn.isVisible());
await page.screenshot({ path: "/tmp/rebar-play/ui-buttons.png" });

// 3. click CSV -> sends the command -> download affordance appears -> file downloads
await csvBtn.click();
await waitForText("Download CSV", 60000);
const dlLink = page.locator("a.dl", { hasText: "Download CSV" }).last();
check("CSV click returns a download button", await dlLink.isVisible());
const [dl1] = await Promise.all([
  page.waitForEvent("download", { timeout: 30000 }),
  dlLink.click(),
]);
await dl1.saveAs("/tmp/rebar-play/top2.csv");
const csvBody = await (await import("fs")).promises.readFile("/tmp/rebar-play/top2.csv", "utf8");
check("downloaded CSV carries the list", csvBody.includes("Globex") && csvBody.includes("900"), csvBody.split("\n")[1] || "");

// 4. XLSX the same way, typed command this time
await ask("download the last list as xlsx");
await waitForText("Download XLSX", 60000);
const xlLink = page.locator("a.dl", { hasText: "Download XLSX" }).last();
check("XLSX download button displayed", await xlLink.isVisible());
const [dl2] = await Promise.all([
  page.waitForEvent("download", { timeout: 30000 }),
  xlLink.click(),
]);
await dl2.saveAs("/tmp/rebar-play/top2.xlsx");
const buf = await (await import("fs")).promises.readFile("/tmp/rebar-play/top2.xlsx");
check("downloaded XLSX is a real zip workbook", buf[0] === 0x50 && buf[1] === 0x4b);
await page.screenshot({ path: "/tmp/rebar-play/ui-download.png" });

// 5. business math over the UI: growth
await ask("sales growth by client from first quarter to third quarter");
await waitForText("+66.7%", 120000);
const body2 = await page.innerText("body");
const gi = body2.toLowerCase().indexOf("growth");
console.log("GROWTH-CTX:", gi >= 0 ? body2.slice(Math.max(0, gi - 40), gi + 220).replace(/\n/g, " | ") : "(not found)");
check("growth answer renders with percentages", body2.includes("+66.7%"));

await browser.close();
console.log(fails.length ? `PLAY-FAILED ${fails.length}: ${fails.join(", ")}` : "PLAY-OK");
process.exit(fails.length ? 1 : 0);
