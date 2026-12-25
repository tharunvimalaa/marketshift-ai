import { defineConfig, devices } from '@playwright/test'

// Own ports, so that a test run never talks to an API or preview that somebody is already using.
const api = Number(process.env.E2E_API_PORT ?? 8017)
const web = Number(process.env.E2E_WEB_PORT ?? 4187)
const python = process.env.PYTHON ?? '.venv/bin/python'

export default defineConfig({
  testDir: 'tests',
  outputDir: 'test-results',
  timeout: 60_000,
  expect: { timeout: 20_000 },
  workers: 1,
  reporter: 'list',
  use: { ...devices['Desktop Chrome'], baseURL: `http://127.0.0.1:${web}`, viewport: { width: 1440, height: 900 }, trace: 'retain-on-failure' },
  webServer: [
    { command: `${python} -m uvicorn marketshift.api.app:app --app-dir src --host 127.0.0.1 --port ${api}`, cwd: '..', url: `http://127.0.0.1:${api}/health`, timeout: 120_000 },
    { command: `npm run build && npx vite preview --port ${web}`, url: `http://127.0.0.1:${web}`, env: { API_URL: `http://127.0.0.1:${api}` }, timeout: 180_000 },
  ],
})
