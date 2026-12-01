# Training on Google Colab (via the official Colab MCP server)

RoadWatch's app stays local, but **training** runs on a temporary Google Colab
GPU, driven through Google's official MCP server. See `docs/DECISIONS.md
ADR-007` for why.

| | Where it runs |
|---|---|
| Dataset download (13.3 GB), extraction, YOLO conversion | Colab runtime |
| YOLOv8 training | Colab runtime (GPU when quota allows) |
| `best.pt` after training | copied back to `backend/models/best.pt` (git-ignored via `*.pt`) |
| FastAPI, SQLite, uploads, inference | **your machine only** — no user media ever leaves it |

Nothing is installed on this machine: the local Python is 3.14 with no GPU, and
PyTorch wheels for it may not exist yet.

---

## 1. One-time Google setup (only step you must do yourself)

I cannot create credentials for your Google account. This is ~10 minutes, free,
and requires **no billing account**.

1. Open <https://console.cloud.google.com/> → **New project** (e.g.
   `roadwatch-training`) → wait for it to become the active project.
2. **APIs & Services → OAuth consent screen**
   - User type **External** → fill in App name and your email → **Save and
     continue**.
   - **Scopes → Add scope** → search and add
     `https://www.googleapis.com/auth/colaboratory`
     (plus `.../userinfo.email`) → **Save and continue**.
   - **Test users → Add users** → add your own Gmail address → **Save**.
3. **APIs & Services → Credentials → Create credentials → OAuth client ID**
   - Application type: **Desktop app** (not "Web application").
   - Name it `opencode-colab` → **Create** → **copy the Client ID and Client
     secret**.
4. Store the two values as environment variables (PowerShell):

   ```powershell
   setx COLAB_MCP_CLIENT_ID "PASTE_CLIENT_ID_HERE"
   setx COLAB_MCP_CLIENT_SECRET "PASTE_CLIENT_SECRET_HERE"
   ```

   Then **fully restart OpenCode** — it reads its environment at startup.
   Never paste these values into `opencode.jsonc` or any file in this repo
   (`.gitignore` covers `.env`, but env vars are safer still).
5. In OpenCode run **`/mcps`**, select **`colab`**, and complete the Google
   sign-in. When it shows `connected`, I can drive Colab.

**Known gotcha:** while the OAuth app is in *Testing* status Google expires
refresh tokens after **7 days**, so you would re-sign-in weekly. Publishing the
app removes that, but may require Google's verification — for personal use,
weekly re-auth is usually the simpler choice.

### Configuration (already in this repo)

`opencode.jsonc` contains the server definition with placeholders only:

```jsonc
"mcp": {
  "servers": {
    "colab": {
      "type": "remote",
      "url": "https://colaboratory.googleapis.com/mcp",
      "codemode": false,
      "oauth": {
        "client_id": "{env:COLAB_MCP_CLIENT_ID}",
        "client_secret": "{env:COLAB_MCP_CLIENT_SECRET}",
        "scope": "https://www.googleapis.com/auth/colaboratory"
      }
    }
  }
}
```

Google's endpoint supports OAuth discovery but **not** dynamic client
registration, which is exactly why a pre-registered client (step 3) is required.

---

## 2. What runs on the runtime

Three small scripts are uploaded to the runtime (via the `get_runtime` HTTP
proxy, `PUT /api/contents/<path>` — never base64 through a tool call):

```text
/content/roadwatch/tools/dataset/extract_rdd2022.py   # nested-ZIP extractor
/content/roadwatch/tools/dataset/rdd2022_to_yolo.py   # VOC -> YOLO converter
/content/roadwatch/tools/train/colab_pipeline.py      # the step runner below
```

Then each step is one short call, sized to fit the MCP `execute_code` 600 s
limit:

| Command | Purpose |
|---|---|
| `python colab_pipeline.py fetch` | download the figshare archive, **verify MD5** before trusting it; resumes partial downloads |
| `python colab_pipeline.py build` | extract `train/` + convert to YOLO (hard-links, so no extra disk) |
| `python colab_pipeline.py deps` | `pip install ultralytics`, print torch/CUDA/device |
| `python colab_pipeline.py train` | start training **in the background**, write `train.log` + `train.pid` |
| `python colab_pipeline.py status` | state, latest `results.csv` metrics, log tail — returns in seconds |
| `python colab_pipeline.py collect` | copy `best.pt` out, print size/MD5 + final metrics |

`status` returning quickly is the point: training keeps running while we poll,
so nothing is ever blocked on the 600 s cutoff.

### The first run = smoke test (2 epochs)

```bash
python colab_pipeline.py fetch
python colab_pipeline.py build
python colab_pipeline.py deps
python colab_pipeline.py train --epochs 2 --model yolov8n
python colab_pipeline.py status      # poll until outcome: completed
python colab_pipeline.py collect
```

Defaults are the smoke test (`--epochs 2`, `yolov8n`, `imgsz 640`,
`--seed 20221029` = the dataset split seed). A real baseline is the same thing
with `--epochs 30`.

`yolov8n.pt` is the **COCO-pretrained starting point for fine-tuning only** —
it is never used for inference. The artifact RoadWatch ships is our trained
`best.pt`. For training from scratch instead, pass `--model yolov8n.yaml`.

---

## 3. Manual fallback (no MCP needed)

If MCP auth fails, the identical steps work in a plain notebook at
<https://colab.research.google.com/> with **Runtime → Change runtime type →
T4 GPU**: upload the three scripts, then run the six commands above in cells.
Only `status`/`collect` would need re-running by hand.

---

## 4. After training

1. `collect` prints the path, size and MD5 of `best.pt`.
2. Download it into `backend/models/best.pt` (already covered by `*.pt` in
   `.gitignore` — weights are never committed).
3. Report metrics as **RDD2022 val metrics only**. They are not a held-out
   Indonesian test set (`docs/DATASET_RDD2022.md §6.5`), and confidence is not
   severity (`AGENTS.md`).

## 5. Limits and risks

| Risk | Behaviour |
|---|---|
| GPU quota / no capacity | `create_runtime` returns `FAILED_PRECONDITION`; I retry another spec, reuse a runtime, or report back |
| Session length | ≤12 h per Colab session; the smoke test is minutes |
| Idle disconnect | avoided — polling keeps the runtime busy |
| Fresh runtime = empty disk | the 13.3 GB archive is re-downloaded and MD5-checked each time (Colab's network, not yours) |
| OAuth refresh token | expires after 7 days in *Testing* status (see §1) |
| Dataset license | CC BY-SA 4.0 + attribution, `docs/DATASET_RDD2022.md §2` |

## 6. Tests

```bash
python tools/dataset/test_extract_rdd2022.py   # layout, test/ skip, traversal guard
python tools/dataset/test_rdd2022_to_yolo.py   # class map, box maths, split policy
python tools/train/test_colab_pipeline.py      # checksums, metric parsing, failure exits
```
