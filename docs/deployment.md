# Deployment

The supported deployment is one machine, bound to localhost.

```bash
make setup && make demo      # http://127.0.0.1:8000, synthetic results if none exist
docker compose up --build    # same, in a container; port published on 127.0.0.1 only
```

| Setting | Default | Notes |
|---|---|---|
| `MARKETSHIFT_ARTIFACTS` | `artifacts` | directory with selections, models and metrics |
| API port | 8000 | `make api` |

- `GET /health` is liveness. `GET /ready` returns 503 until at least one mode has results.
- The live feed connects on first use and disconnects when idle.
- Requests from other websites, other local ports or other hostnames are refused, for reads as well as controls, because opening a live view starts the feed. Pages cannot put the app in a frame. Another page can still open the app in a new
  window, as any link can; if Live was the last mode used, that starts the public feed.
- `.dockerignore` is an allowlist. `make docker-check` lists what a build would send and fails if it includes a key, data or models. Run it before every build.
- Jobs started from the UI run a fixed list of commands. There is no way to pass a shell string.

## Before exposing it to a network
This is not done, and should be a deliberate decision:
1. Put it behind a reverse proxy with TLS and authentication.
2. Disable the job endpoints.
3. Check the providers' terms for what you show ([data licensing](data_licensing.md)). A public live view redistributes Coinbase's feed.
4. Load models only from your own `artifacts/`. Checkpoints for baselines are pickles, which can execute code.
