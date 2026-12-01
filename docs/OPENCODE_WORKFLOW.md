# OpenCode Vibecoding Workflow

## 1. Recommended working style

Use OpenCode as an incremental pair programmer. Ask it to inspect, plan, implement one small phase, run checks, and summarize. Avoid asking it to build the entire product in one prompt.

OpenCode reads the root `AGENTS.md`. The root `opencode.jsonc` also registers the product and technical documents in `docs/` as additional instructions.

## 2. First prompt — inspect before coding

```text
Read AGENTS.md and all documents registered in opencode.jsonc.
Inspect the current repository. Do not modify files yet.
Tell me:
1. what already exists,
2. what is missing for Phase 0,
3. any conflicts between existing code and the project specifications,
4. the smallest safe implementation plan.
Do not implement later phases.
```

## 3. Phase prompts

### Phase 0

```text
Implement only Phase 0 from docs/IMPLEMENTATION_PLAN.md.
Inspect existing files first and preserve working code.
Create the minimal FastAPI health endpoint and React/Vite app shell, plus .gitignore and .env.example.
Do not implement YOLO, upload, database models, or RTSP yet.
Run the available checks and report exact results.
```

### Phase 1

```text
Implement only Phase 1 from docs/IMPLEMENTATION_PLAN.md.
Use SQLite and SQLAlchemy. Add uploads, processing_jobs, and detections models, database initialization, and a safe local storage service.
Do not implement inference or frontend upload UI yet.
Add tests for database persistence and storage path traversal protection.
Run tests and report results.
```

### Phase 2

```text
Implement only Phase 2 from docs/IMPLEMENTATION_PLAN.md.
Build the complete image upload-to-result vertical slice using the configured custom YOLO model.
If the model file is missing, implement a clear MODEL_NOT_AVAILABLE response; do not use a generic pretrained model as a substitute.
Keep routes thin and inference in a service module. Add tests using a mocked detector where appropriate, then run checks.
```

### Phase 3

```text
Implement only Phase 3 from docs/IMPLEMENTATION_PLAN.md.
Add bounded local video processing jobs, frame sampling, progress persistence, and frontend job status.
Ensure long video processing does not block the API health/status endpoints.
Use safe FFmpeg invocation with timeouts. Add tests for completed and failed jobs.
Do not add RTSP yet.
```

### Phase 4

```text
Implement only Phase 4 from docs/IMPLEMENTATION_PLAN.md.
Add history filters, detail view, and CSV export first. Add PDF only if the CSV workflow is complete and tested.
Do not expose absolute local filesystem paths in API responses.
```

### Phase 6 — optional RTSP

```text
Implement the optional local simulated RTSP feature described in docs/ARCHITECTURE.md and Phase 6 of docs/IMPLEMENTATION_PLAN.md.
Use only a local MediaMTX demo stream and a road video that we own or are permitted to process.
Do not scrape CCTV websites, discover cameras, bypass authentication, or accept arbitrary remote stream URLs.
Clearly label the source as SIMULATION.
```

## 4. Code review prompt

```text
Review the changes from the last task against AGENTS.md and docs/REQUIREMENTS.md.
Look for correctness bugs, missing validation, path traversal, unsafe subprocess use, unhandled job failures, data consistency issues, and UI states.
Do not change code yet. Report findings by severity and include file/line references.
```

## 5. Debugging prompt

```text
Reproduce the reported issue from the current code. Inspect relevant logs and files before editing.
Explain the root cause briefly, implement the smallest fix, add or update a regression test, and run the focused test plus relevant broader checks.
Do not refactor unrelated code.
```

## 6. Rules for every task

- Ask the agent to implement one phase at a time.
- Require a short plan before a multi-file change.
- Ask it to run tests after code changes.
- Review diffs before accepting changes.
- Do not allow fabricated model outputs or fake success states.
- Keep the docs aligned when API, database, configuration, or behavior changes.
