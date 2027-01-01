# Frontend of The Shovel

The web app for [The Shovel](../README.md): React 19, TypeScript and Vite. It holds sign-in, the project list, the project workspace (documents on the left, chat in the middle, sources on the right), the admin page and the support page.

## Run

Needs Node 20 (the version CI and the Dockerfile use) and a running backend.

```bash
npm ci
npm run dev        # Vite, http://localhost:5173
npm run build      # type check, then writes dist/
npm run preview    # serves dist/ locally
```

There is no dev proxy. The app calls the backend at `VITE_API_BASE`, which defaults to `http://localhost:8000`. Set it only if the backend is somewhere else. It is read at build time.

`dist/` is not in git. The backend serves it from `/` when it exists, so restart the backend after the first build. The Docker image builds it with an empty `VITE_API_BASE` (same address as the backend) and sets `VITE_BUILD_ID` to the commit, which the app uses to tell a user that a newer build is live.

## Check

```bash
npm run lint                                          # ESLint; errors fail CI, warnings do not
node --test $(find src -name '*.test.mjs' | sort)     # unit tests, no test framework
```

Both run in the `eslint` job of `.github/workflows/lint.yml`. The browser tests are in `../tests/browser` and run nightly (`browser-nightly.yml`). They have been failing since 9 December 2026 (checked on 1 January 2027 at commit `85c6d45`).

## Layout

| Path | Contents |
|---|---|
| `src/App.tsx` | Routes: `/`, `/login`, `/welcome`, `/support`, `/projects/:id`, `/admin` |
| `src/pages/` | One file per page. `ProjectWorkspace.tsx` is the main screen |
| `src/chat/` | Message list, composer, steps of an answer, sources, "Why this answer", feedback |
| `src/layout/` | Workspace shell with left and right panels |
| `src/documents/` | Document preview and graph |
| `src/project/` | Project calendar, and the Scheduler panel, which shows only while the server has `SCHEDULER_ENABLED` on |
| `src/auth/`, `src/theme/`, `src/components/` | Sign-in state, light and dark theme, shared parts |
| `src/lib/` | API client, reconnect, build check, token storage |

`react-hooks/rules-of-hooks` is an ESLint error on purpose. The reason is in `eslint.config.js`. Do not lower it.
