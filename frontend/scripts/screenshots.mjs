// Captures every workspace. Needs a running API and a server for the page.
// MODE=synthetic|historical|live  BASE_URL=http://127.0.0.1:8000  OUT=../docs/screenshots  SIZE=1440x900
import { mkdir } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { resolve } from 'node:path'
import { chromium } from '@playwright/test'

const { MODE = 'historical', BASE_URL = 'http://127.0.0.1:8000', OUT, SIZE = '1440x900' } = process.env
if (!['synthetic', 'historical', 'live'].includes(MODE)) throw new Error(`Unknown MODE: ${MODE}`)
const [width, height] = SIZE.split('x').map(Number)
const out = OUT ? resolve(OUT) : fileURLToPath(new URL('../../docs/screenshots', import.meta.url))
await mkdir(out, { recursive: true })
const browser = await chromium.launch()
try {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 2 })
  await page.addInitScript((mode) => localStorage.setItem('marketshift-ui', JSON.stringify({ state: { mode }, version: 0 })), MODE)
  for (const id of ['market', 'research', 'simulation', 'performance', 'uncertainty', 'data', 'experiments', 'system']) {
    await page.goto(`${BASE_URL}/#/${id}`)
    await page.locator('h1').waitFor()
    await page.waitForTimeout(MODE === 'live' && id === 'market' ? 100_000 : 1500)
    await page.waitForFunction(() => ![...document.querySelectorAll('main *')].some((e) => e.childElementCount === 0 && e.textContent === 'Loading'), null, { timeout: 60_000 })
    await page.waitForTimeout(1500)
    const missing = await page.locator('[data-state]:not([data-state=empty])').count()
    await page.screenshot({ path: `${out}/${MODE}-${id}.png` })
    console.log(`${out}/${MODE}-${id}.png${missing ? `  (${missing} panels without data)` : ''}`)
  }
} finally {
  await browser.close()
  if (MODE === 'live') await fetch(`${BASE_URL}/api/v1/live/stop`, { method: 'POST' }).catch(() => undefined)
}
