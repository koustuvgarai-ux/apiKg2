# Fashion-MNIST ONNX API

You send one clothing photo. The API turns it into a 28 x 28 grayscale image, runs a saved ONNX model, and returns one class number plus one class name.

This branch serves the model. It does not train one.

Read this page in order. The pictures come first. Open a section only when you want the next level of detail.

## Start here

Use two terminals. Stay in this project folder for every command.

Terminal 1, the API:

```bash
uv sync
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Wait until the log says `ONNX model loaded successfully` and `Application startup complete`.

Terminal 2, checks and the page:

```bash
curl http://127.0.0.1:8000/health/ready
curl -F "file=@/path/to/photo.png" http://127.0.0.1:8000/predict
uv sync --extra frontend --group dev
API_BASE_URL=http://127.0.0.1:8000 uv run streamlit run frontend/streamlit_app.py
```

Open http://127.0.0.1:8501. Upload a photo and press **Generate Prediction**.

Defaults for local use:

- API: http://127.0.0.1:8000
- Page: http://127.0.0.1:8501

The page already uses `http://127.0.0.1:8000` when `API_BASE_URL` is not set. In Docker Compose, Compose sets `API_BASE_URL=http://backend:8000`.

A good prediction looks like this:

```json
{"prediction": 9, "message": "Ankle boot"}
```

`prediction` is the class number. `message` is the class name.

## 1. Architecture

This is the whole system. The page is optional. `curl` can call FastAPI directly.

```mermaid
flowchart TD
  you[You]
  page[Streamlit page]
  api[FastAPI in app/main.py]
  prep[ONNXModel in app/inference.py]
  runtime[ONNX Runtime on CPU]
  onnx[artifacts/fashion_classifier.onnx]
  contract[artifacts/fashion_classifier_contract.json]

  you -->|upload a photo| page
  you -->|curl POST /predict| api
  page -->|POST /predict| api
  api -->|image bytes, max 5 MB| prep
  prep -->|read ten class names| contract
  prep -->|float32 image, shape 1 x 1 x 28 x 28| runtime
  runtime -->|run the graph| onnx
  onnx -->|10 logits| runtime
  runtime -->|scores| prep
  prep -->|class number| api
  api -->|JSON prediction and message| you
  api -->|same JSON| page
```

Each box has one job:

| Box | Job | File |
| --- | --- | --- |
| Streamlit page | Upload form and result panel | `frontend/streamlit_app.py` |
| FastAPI | HTTP, size check, JSON | `app/main.py` |
| ONNXModel | Resize, scale, call the runtime | `app/inference.py` |
| ONNX file | The trained graph, already exported | `artifacts/fashion_classifier.onnx` |
| Contract | Input shape and the ten class names | `artifacts/fashion_classifier_contract.json` |

The model is loaded once, when the API process starts. Every photo reuses that same session.

## 2. Request flow

This is one photo, in time order.

```mermaid
sequenceDiagram
  actor You
  participant Page as Streamlit
  participant API as FastAPI
  participant Model as ONNXModel
  participant ORT as ONNX Runtime

  You->>Page: Choose a photo and press Generate Prediction
  Page->>API: POST /predict, form field name file
  API->>API: Read at most 5 MB plus 1 byte
  alt File is larger than 5 MB
    API-->>Page: HTTP 413
  else File is small enough
    API->>Model: predict(image_bytes)
    Model->>Model: Grayscale, 28 x 28, divide by 255
    Model->>ORT: input name images, shape 1,1,28,28
    ORT-->>Model: logits, shape 1,10
    Model-->>API: class number, for example 9
    API-->>Page: prediction 9, message Ankle boot
    Page-->>You: Show the name and the number
  end
```

If you use `curl`, skip the Streamlit lines. The API steps stay the same.

## 3. Maps

Same system, three zoom levels. Level 1 is the machines. Level 2 is the folders. Level 3 is the function calls.

### Level 1, ports

| You run | Who listens | Address you open |
| --- | --- | --- |
| `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000` | API on this computer | http://127.0.0.1:8000/docs |
| `API_BASE_URL=http://127.0.0.1:8000 uv run streamlit run frontend/streamlit_app.py` | Page on this computer | http://127.0.0.1:8501 |
| `docker compose up --build` | Page published, API private to Docker | http://127.0.0.1:8501 |

Inside Docker, `compose.yaml` maps the page as `8501:8501`. The page reaches the API at `http://backend:8000`. The backend only uses `expose: "8000"`, so port 8000 is not opened on your computer. Open the page at http://127.0.0.1:8501.

### Level 2, folders

```text
pytorch-onnx-fastapi/
  app/
    main.py            routes: /health/live, /health/ready, /predict
    inference.py       ONNXModel.predict
    schemas.py         PredictionResponse
  frontend/
    streamlit_app.py   page
    api_client.py      HTTP client used by the page
    components/
      input_form.py    upload button
      result_view.py   class name and class number
  artifacts/
    fashion_classifier.onnx
    fashion_classifier_contract.json
  tests/               pytest
  Dockerfile           API image
  Dockerfile.frontend  page image
  compose.yaml         both images
  pyproject.toml       packages
```

A few Python files begin with a long block of lines that start with `#`. Python skips those lines. The live code is the part after that block.

### Level 3, call chain

```text
frontend/streamlit_app.py
  render_input_form()                         frontend/components/input_form.py
  predict(base_url, image, filename)          frontend/api_client.py
    POST {API_BASE_URL}/predict
      predict(file)                           app/main.py
        ONNXModel.predict(image_bytes)        app/inference.py
          Pillow: grayscale 28 x 28
          NumPy: divide by 255, shape 1,1,28,28
          session.run(input name "images")
        class_names[number]                  from the contract
      PredictionResponse                      app/schemas.py
  render_prediction_result(result)            frontend/components/result_view.py
```

## 4. Classes and model contract

`prediction` is the row number. `message` is the name in that row.

| Number | Name |
| --- | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

The contract file fixes the tensor the ONNX file will accept:

| Field | Value |
| --- | --- |
| Input name | `images` |
| Input shape | `[1, 1, 28, 28]` |
| Layout | NCHW: batch, channels, height, width |
| Channels | 1, grayscale |
| Pixel range | 0.0 to 1.0 |
| Output name | `logits` |
| Output shape | `[1, 10]` in the class order above |

Both artifact files must be present. If either is missing, or the contract does not list ten names, or the ONNX input name is not `images`, the API stops during startup.

## 5. Commands, one step at a time

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

### Step 1, install the API

```bash
uv sync
```

This creates `.venv` and installs FastAPI, Uvicorn, ONNX Runtime, Pillow, NumPy, Pydantic, and python-multipart. python-multipart is what lets FastAPI read an uploaded file.

### Step 2, start the API

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

| Piece | Meaning |
| --- | --- |
| `uv run` | Use this project's virtual environment |
| `uvicorn` | The server program |
| `app.main:app` | Object `app` in file `app/main.py` |
| `--host 127.0.0.1` | This computer only |
| `--port 8000` | Port |

Leave that terminal open. Open http://127.0.0.1:8000/docs to try the routes in the browser.

### Step 3, health

```bash
curl http://127.0.0.1:8000/health/live
```

```json
{"status": "alive"}
```

The process answered. The model might still be down.

```bash
curl http://127.0.0.1:8000/health/ready
```

```json
{"status": "ready", "model": "loaded"}
```

`ready` means `ONNXModel()` finished at startup. `GET /health` is the same check and is hidden from `/docs`.

### Step 4, one prediction with curl

```bash
curl -F "file=@/path/to/photo.png" http://127.0.0.1:8000/predict
```

`-F` sends a form. The field name is `file`. Any PNG or JPEG is fine. The server resizes it.

```json
{"prediction": 5, "message": "Sandal"}
```

The same call in Python:

```python
import requests

with open("photo.png", "rb") as image_file:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("photo.png", image_file, "image/png")},
        timeout=15,
    )

response.raise_for_status()
print(response.json())
```

### Step 5, the page

```bash
uv sync --extra frontend --group dev
API_BASE_URL=http://127.0.0.1:8000 uv run streamlit run frontend/streamlit_app.py
```

`--extra frontend` adds Streamlit and requests. `--group dev` adds pytest.

The page default is `http://127.0.0.1:8000`. Streamlit opens http://127.0.0.1:8501.

On the page:

1. Sidebar, **Check API Health**. Success text is `Backend status: ready`.
2. Upload a clothing photo.
3. Press **Generate Prediction**.
4. Read the class name and the class number.

No file yet: the page shows `Upload a clothing image first.` and does not call the API.

### Step 6, tests

```bash
uv run pytest
```

`tests/test_api.py` uses a stand-in model, so those tests do not need the ONNX file. `tests/test_inference.py` loads the real ONNX file and runs one prediction.

### Step 7, Docker

```bash
docker compose up --build
```

Open http://127.0.0.1:8501. The frontend service publishes `8501:8501`. The backend stays on the Docker network at `http://backend:8000` and is not published on your computer.

Stop with Ctrl+C, then:

```bash
docker compose down
```

## 6. Code, line by line

Open one block at a time. Each block is the live code, then the lines in order.

<details>
<summary>Startup, app/main.py</summary>

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        app.state.model = ONNXModel()
        yield
    finally:
        app.state.model = None

app = FastAPI(
    title="PyTorch to ONNX API",
    version="1.0.0",
    lifespan=lifespan,
)
```

1. Uvicorn imports `app` from `app/main.py` and starts the lifespan.
2. `app.state.model = None` means "not ready yet".
3. `ONNXModel()` opens the ONNX file and the contract, then builds one CPU session.
4. `yield` is the moment requests are allowed.
5. On shutdown, `finally` drops the model reference.
6. Later requests read `app.state.model`. They do not load the file again.

`ONNXModel()` itself, in order:

1. Path defaults to `artifacts/fashion_classifier.onnx`.
2. The contract must be the file `fashion_classifier_contract.json` in that same folder.
3. Missing file: `FileNotFoundError`, and the process does not stay up as ready.
4. `class_names` must have length 10.
5. Session provider is `CPUExecutionProvider`.
6. The session input name must equal the contract input name, `images`.

</details>

<details>
<summary>POST /predict, app/main.py</summary>

```python
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

def predict(http_request: Request, file: UploadFile = File(...)):
    model = getattr(http_request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not ready")

    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 5 MB.")

    try:
        prediction = model.predict(image_bytes)
        predicted_class = prediction[0]
        return {
            "prediction": predicted_class,
            "message": model.class_names[predicted_class],
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    except Exception:
        raise HTTPException(status_code=500, detail="Internal prediction error")
```

1. This is a normal `def`, so FastAPI runs it on a worker thread. The ONNX call does not block the event loop.
2. `File(...)` requires a form field named `file`. If it is missing, FastAPI returns 422 before this body runs.
3. No model on `app.state`: return 503.
4. `5 * 1024 * 1024` is 5 MB.
5. `read(limit + 1)` stops after one extra byte, so a huge file is not stored in full.
6. Longer than 5 MB: return 413.
7. `model.predict` returns a one-item list, for example `[9]`.
8. `prediction[0]` is the class number.
9. `class_names[9]` is `Ankle boot`, from the contract order.
10. `PredictionResponse` in `app/schemas.py` requires `prediction: int` and `message: str`.
11. A bad image raises `ValueError` inside `predict`. The route turns that into HTTP 400.
12. Any other failure is logged and returned as HTTP 500 with a fixed sentence. The traceback stays in the server log.

</details>

<details>
<summary>Image to class number, app/inference.py</summary>

```python
with Image.open(io.BytesIO(image_bytes)) as image:
    grayscale = image.convert("L").resize(
        (28, 28),
        Image.Resampling.BILINEAR,
    )
    pixels = np.array(grayscale, dtype=np.float32, copy=True)

pixels /= 255.0
input_array = np.ascontiguousarray(pixels.reshape(1, 1, 28, 28))

outputs = self.session.run(None, {self.input_name: input_array})
logits = outputs[0]
predictions = np.argmax(logits, axis=1)
return predictions.tolist()
```

1. `BytesIO` lets Pillow read the upload without a temp file on disk.
2. `convert("L")` keeps one gray channel.
3. `resize((28, 28))` matches the model. Bilinear is the resample filter.
4. `np.array(..., copy=True)` copies pixels into `float32` before Pillow closes the image.
5. `pixels /= 255.0` maps 0..255 onto 0.0..1.0. That matches `ToTensor()` in the contract.
6. `reshape(1, 1, 28, 28)` adds batch and channel. Order is NCHW.
7. `ascontiguousarray` packs the grid into one memory block for ONNX Runtime.
8. `session.run` uses input name `images`.
9. `outputs[0]` has shape `[1, 10]`. Column 0 is T-shirt/top. Column 9 is Ankle boot.
10. `argmax` on axis 1 picks the highest score. That index is the class number.
11. `tolist()` returns a plain Python list, such as `[9]`.
12. If the logit shape is not `[1, 10]`, the method raises `RuntimeError`. The route returns HTTP 500.
13. If Pillow cannot read the bytes, it raises `OSError`. The method turns that into `ValueError`, and the route returns HTTP 400: `Could not read that file as an image.`

</details>

<details>
<summary>Page call, frontend/</summary>

The page reads the API address once:

```python
API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)
```

Local default is http://127.0.0.1:8000. In Docker Compose, Compose sets `API_BASE_URL=http://backend:8000`. The page itself listens on http://127.0.0.1:8501.

After a file is chosen, `frontend/api_client.py` sends it:

```python
requests.request(
    method="POST",
    url=f"{base_url.rstrip('/')}/predict",
    files={"file": (filename, image, "application/octet-stream")},
    timeout=15,
)
```

1. `rstrip('/')` avoids a double slash if the base URL already ends with `/`.
2. The form field name is `file`, the same name FastAPI expects.
3. Timeout is 15 seconds.
4. The client accepts the JSON only when `prediction` is an int and `message` is a str. A bool is rejected, because `bool` is a subclass of `int` in Python.
5. `result_view.py` shows `message` as the class name and `prediction` as the class number.

Health is a separate call: `GET {API_BASE_URL}/health/ready`. The client accepts it only when `status` is `ready`.

</details>

## 7. HTTP results

| Status | When | Body |
| --- | --- | --- |
| 200 | Prediction worked | `{"prediction": 9, "message": "Ankle boot"}` |
| 200 | Process is up | `{"status": "alive"}` |
| 200 | Model is loaded | `{"status": "ready", "model": "loaded"}` |
| 400 | Bytes are not a readable image | `{"detail": "Could not read that file as an image."}` |
| 413 | File is larger than 5 MB | `{"detail": "Image is larger than 5 MB."}` |
| 422 | No form field named `file` | FastAPI validation error |
| 503 | Model is not on `app.state` | `{"detail": "Model is not ready"}` |
| 500 | Inference failed for another reason | `{"detail": "Internal prediction error"}` |

## 8. Packages

| Role | Packages |
| --- | --- |
| API | fastapi, uvicorn, onnxruntime, pillow, numpy, pydantic, python-multipart |
| Page | streamlit, requests, plus the API packages |
| Tests | pytest, pytest-cov, httpx |

The API image runs `uv sync --frozen --no-dev`, so it does not install the page or the tests. The page image adds the `frontend` extra.
