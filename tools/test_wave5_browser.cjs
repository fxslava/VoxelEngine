// Offline smoke test. Playwright loads the local HTML in an installed Chrome.
const { chromium } = require("playwright");
const { resolve } = require("node:path");
const { pathToFileURL } = require("node:url");

async function inspect(browser, name) {
  const page = await browser.newPage({ viewport: { width: 1540, height: 950 } });
  const errors = [];
  page.on("pageerror", err => errors.push(String(err)));
  await page.goto(pathToFileURL(resolve(name)).href);
  await page.waitForSelector("#chart", { timeout: 30000 });
  for (const width of [1540, 730]) {
    await page.setViewportSize({ width, height: 950 });
    await page.locator("#switch button").last().click();
    await page.locator("#step").selectOption({ index: 2 });
    await page.locator("#next").click();
    await page.locator("#plus").click();
    await page.locator("#focus").check();
    await page.locator("#links").uncheck();
    const chart = page.locator("#chart");
    const rect = await chart.boundingBox();
    if (!rect || rect.width < 400 || rect.height < 100) throw Error("Chart hidden");
    await chart.hover({ position: { x: 350, y: 80 } });
    await page.mouse.wheel(0, -100);
    await page.locator("#full").click();
    await page.locator("#switch button").first().click();
    const scrollWidth = await page.locator("body").evaluate(b => b.scrollWidth);
    if (scrollWidth > width) throw Error("Horizontal overflow");
    console.log(name, width, rect, await page.locator("#range").textContent(), scrollWidth);
    await page.screenshot({ path: name + "." + width + ".png" });
  }
  if (errors.length) throw Error(errors.join("\n"));
  await page.close();
}

async function main(names) {
  if (!names.length) throw Error("Pass one or more local HTML charts");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH, headless: true, args: ["--disable-gpu"],
  });
  try {
    for (const name of names) await inspect(browser, name);
  } finally {
    await browser.close();
  }
}

main(process.argv.slice(2)).catch(err => {
  console.error(err);
  process.exitCode = 1;
});
