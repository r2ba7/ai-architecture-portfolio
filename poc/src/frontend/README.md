# Frontend

The web page of Musa3id: React, TypeScript and Vite. It talks only to the Backend (`/api`, port 8000).

| File | What it does |
|---|---|
| `src/App.tsx` | Sign-in, chat, progress while an answer is made, sources |
| `src/Feedback.tsx` | Thumbs per answer, rating per conversation |
| `src/Chart.tsx` | Charts of query results |
| `src/History.tsx` | The user's own earlier conversations, to read only |
| `src/DebugPanel.tsx` | Details of each step, for everyone unless `IS_HIDDEN` is set in the Backend |
| `src/Documents.tsx` | Upload, review and delete documents, for admins |
| `src/api.ts` | All calls to the Backend |

```
npm install
npm run dev      # http://localhost:5173
npm run build    # type check and production build
npm run lint
```

`scripts/start_all.py` starts it together with all other services: see [the PoC README](../../README.md).
