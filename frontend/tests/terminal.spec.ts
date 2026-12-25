import { expect, test as base, type Page } from '@playwright/test'

const WORKSPACES = [
  ['market', 'Market Terminal'], ['research', 'AI Research Laboratory'], ['simulation', 'Simulation Studio'], ['performance', 'Performance Laboratory'],
  ['uncertainty', 'Uncertainty Intelligence'], ['data', 'Market Data Explorer'], ['experiments', 'Experiment Manager'], ['system', 'System Monitoring'],
] as const

/** Every test starts in synthetic mode and fails on console errors, unless it provokes them on purpose. */
const test = base.extend<{ allowErrors: boolean; quiet: undefined }>({
  allowErrors: [false, { option: true }],
  quiet: [async ({ page, allowErrors }, use) => {
    const errors: string[] = []
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
    page.on('pageerror', (e) => errors.push(e.message))
    await page.addInitScript(() => { if (!localStorage.getItem('marketshift-ui')) localStorage.setItem('marketshift-ui', JSON.stringify({ state: { mode: 'synthetic' }, version: 0 })) })
    await use(undefined)
    if (!allowErrors) expect(errors).toEqual([])
  }, { auto: true }],
})

const open = async (page: Page, id: string) => {
  await page.goto(`/#/${id}`)
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await expect(page.getByTestId('connection')).toContainText('API connected')
}
const settled = async (page: Page) => { await expect(page.getByText('Loading', { exact: true })).toHaveCount(0) }
const controls = (page: Page) => page.getByTestId('controls')
const clock = (page: Page) => page.getByTestId('replay-clock')

test('starts and navigates across all eight workspaces', async ({ page }) => {
  await open(page, 'market')
  const nav = page.getByRole('navigation', { name: 'Workspaces' })
  for (const [id, title] of WORKSPACES) {
    await nav.getByRole('link', { name: title }).click()
    await expect(page).toHaveURL(new RegExp(`#/${id}$`))
    await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
    await settled(page)
    await expect(page.getByText('This workspace stopped working')).toHaveCount(0)
    await expect(page.locator('[data-state=error]')).toHaveCount(0)
  }
  await page.keyboard.press('3')
  await expect(page.getByRole('heading', { level: 1, name: 'Simulation Studio' })).toBeVisible()
})

test.describe('data modes', () => {
  test.use({ allowErrors: true }) // Real-data artifacts may not exist yet; the browser logs each 503.
  test('synthetic data is marked and the choice survives a reload', async ({ page }) => {
    await open(page, 'market')
    await expect(page.getByTestId('synthetic-banner')).toContainText('not from a market')
    await expect(page.getByTestId('badge-synthetic').first()).toBeVisible()
    await page.getByRole('group', { name: 'Data mode' }).getByText('Replay').click()
    await expect(page.locator('[data-mode=historical]')).toBeVisible()
    await expect(page.getByTestId('synthetic-banner')).toHaveCount(0)
    await expect(page.getByTestId('badge-synthetic')).toHaveCount(0)
    await page.reload()
    await expect(page.locator('[data-mode=historical]')).toBeVisible()
  })
})

test('instrument and forecast parameters change the forecast request and the card', async ({ page }) => {
  await open(page, 'market')
  const card = page.getByRole('region', { name: 'Liquidity-cost forecast' })
  await expect(card.getByTestId('abstention')).toBeVisible()
  await controls(page).getByRole('combobox', { name: 'Instrument' }).selectOption('SYNB-USD')
  await controls(page).getByText('Sell', { exact: true }).click()
  const sent = page.waitForRequest((r) => /notional=500000/.test(r.url()) && /side=sell/.test(r.url()) && /SYNB-USD/.test(r.url()))
  await controls(page).getByRole('combobox', { name: 'Order size' }).selectOption('500000')
  await sent
  await expect(card).toContainText(/sell \$500/i)
  await expect(card).toContainText('+30 s')
})

test('replay plays, pauses, steps, and never asks for data after the clock', async ({ page }) => {
  const late: string[] = [], retro: string[] = []
  await open(page, 'market')
  await settled(page)
  const day = '2025-09-01'
  await controls(page).getByRole('combobox', { name: 'Session' }).selectOption(day)
  await settled(page)
  const before = await clock(page).innerText()
  await page.getByRole('button', { name: 'Back 30 seconds' }).click()
  await expect(clock(page)).not.toHaveText(before)
  const at = Date.parse(`${day}T${(await clock(page).innerText()).slice(0, 8)}Z`) * 1000 + 1e6
  page.on('request', (r) => {
    const q = new URL(r.url()).searchParams
    for (const k of ['ts', 'end', 't']) if (Number(q.get(k)) > at) late.push(r.url())
    if (q.get('retrospective') === 'true') retro.push(r.url())
  })
  await controls(page).getByText('Sell', { exact: true }).click()
  await settled(page)
  await page.waitForTimeout(1000)
  expect(late).toEqual([])
  expect(retro).toEqual([])
  await expect(page.getByText('Realised at target time')).toHaveCount(0)
  await page.getByRole('checkbox', { name: 'Retrospective' }).check()
  await expect(page.getByText('Realised at target time').first()).toBeVisible()
  await page.getByRole('checkbox', { name: 'Retrospective' }).uncheck()

  const paused = await clock(page).innerText()
  await page.getByRole('main').focus()
  await page.keyboard.press('Space')
  await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible()
  await expect(clock(page)).not.toHaveText(paused)
  await page.getByRole('button', { name: 'Pause' }).click()
  const stopped = await clock(page).innerText()
  await page.waitForTimeout(700)
  await expect(clock(page)).toHaveText(stopped)
})

test('experiments can be filtered and opened, and a task needs a second click', async ({ page }) => {
  const posts: string[] = []
  page.on('request', (r) => { if (r.method() !== 'GET') posts.push(r.url()) })
  await open(page, 'experiments')
  const list = page.getByRole('region', { name: 'Completed experiments' })
  const row = list.locator('tbody button').nth(1)
  const id = await row.innerText()
  await row.click()
  await expect(page.getByRole('region', { name: 'Configuration' })).toContainText(id)
  await page.getByRole('searchbox', { name: 'Filter experiments' }).fill('no-such-experiment')
  await expect(list).toContainText('No experiment matches the filter')
  await page.getByRole('button', { name: /^Start / }).first().click()
  await expect(page.getByRole('button', { name: 'Start now' })).toBeVisible()
  await page.getByRole('button', { name: 'Do not start' }).click()
  expect(posts).toEqual([])
})

test.describe('benchmarks', () => {
  test.use({ allowErrors: true }) // the browser logs the 503 that a copy without results answers
  test('served numbers are shown with their notes, or their absence is explained', async ({ page, request }) => {
    const r = await request.get('/api/v1/benchmarks')
    await open(page, 'performance')
    if (r.status() === 503) {
      await expect(page.locator('[data-state=missing]').first()).toContainText('no benchmark results')
      return
    }
    expect(r.ok()).toBe(true)
    await settled(page)
    const notes = (JSON.stringify(await r.json()).match(/"note":\s*"([^"]+)"/g) ?? []).map((x) => x.replace(/^"note":\s*"/, '').slice(0, -1))
    expect(notes.length).toBeGreaterThan(0)
    await expect(page.getByRole('main')).toContainText(notes[0] as string)
    await page.getByRole('tab', { name: /accuracy/i }).click()
    await expect(page.getByRole('region', { name: 'Accuracy against inference latency' }).locator('.main-svg').first()).toBeVisible()
  })
})

test('a panel opens full screen and Escape closes it', async ({ page }) => {
  await open(page, 'market')
  await settled(page)
  const panel = page.getByRole('region', { name: 'Order book', exact: true })
  const small = (await panel.boundingBox())?.width ?? 0
  await panel.getByRole('button', { name: /full screen/i }).click()
  await expect.poll(async () => (await panel.boundingBox())?.width ?? 0).toBeGreaterThan(1300)
  await page.keyboard.press('Escape')
  await expect.poll(async () => (await panel.boundingBox())?.width ?? 0).toBeCloseTo(small, 0)
})

test.describe('failures', () => {
  test.use({ allowErrors: true })
  test('missing artifacts are explained, not shown as errors', async ({ page }) => {
    await page.route(/\/api\/v1\/(evaluation|calibration|simulations|predictions?)/, (r) => r.fulfill({ status: 503, json: { detail: 'metrics/hf.json has not been produced yet' } }))
    await open(page, 'research')
    const n = page.locator('[data-state=missing]').first()
    await expect(n).toContainText('metrics/hf.json has not been produced yet')
    await expect(n).toContainText('scripts/')
  })
  test('a stopped API is announced and the page recovers', async ({ page }) => {
    await open(page, 'market')
    await settled(page)
    const dead = /\/(api\/v1|health|ready)/
    await page.route(dead, (r) => r.abort())
    await expect(page.getByTestId('connection')).toContainText('API disconnected')
    await expect(page.getByRole('alert').first()).toContainText('not responding')
    await page.getByRole('link', { name: 'System Monitoring' }).click()
    await expect(page.locator('[data-state=offline]').first()).toBeVisible()
    await page.unroute(dead)
    await expect(page.getByTestId('connection')).toContainText('API connected')
    await expect(page.locator('[data-state=offline]')).toHaveCount(0)
  })
})

for (const [width, height] of [[1440, 900], [1024, 768], [390, 844]] as const) {
  test(`no horizontal page overflow at ${width}x${height}`, async ({ page }) => {
    await page.setViewportSize({ width, height })
    for (const [id, title] of WORKSPACES) {
      await open(page, id)
      await expect(page.getByRole('heading', { level: 1, name: title })).toBeVisible()
      await settled(page)
      expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), id).toBeLessThanOrEqual(0)
    }
    if (width === 390) {
      await page.getByRole('button', { name: 'Open navigation' }).click()
      await page.getByRole('dialog').getByRole('link', { name: 'Simulation Studio' }).click()
      await expect(page.getByRole('heading', { level: 1, name: 'Simulation Studio' })).toBeVisible()
    }
  })
}
