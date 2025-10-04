# Exoplanet Identification Web Application

End-to-end stack for NASA Space Apps: a scikit-learn Random Forest classifier
exposed via an Express API and consumed by a React front-end.

## Project layout

```text
.
├── client/              # React single-page app (Vite)
├── ml/                  # Python training + inference scripts
├── server/              # Express.js backend that bridges React ↔ Python
└── README.md
```

## 1. Prepare the Python environment

```powershell
# From the repository root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ml\requirements.txt
```

Place the Kepler, K2, and TESS CSV files inside `ml/data/`. The filenames do not
matter as long as they end with `.csv`.

### Train the model

```powershell
python ml\model.py
```

This command outputs validation metrics and writes:

- `ml/models/exoplanet_model.joblib` – the trained pipeline
- `ml/models/model_metadata.json` – feature names and class labels used by the UI

You can override defaults, e.g.:

```powershell
python ml\model.py --test-size 0.25 --random-state 123
python ml\model.py --data "ml\data\kepler.csv" "ml\data\k2.csv" "ml\data\tess.csv"
```

## 2. Install Node.js dependencies

```powershell
cd server
npm install
cd ..\client
npm install
```

## 3. Run the stack locally

Open two terminals (activate the Python virtual environment in the one that runs
the server so the `python` executable is in PATH):

```powershell
# Terminal 1 – Express API
cd server
npm run dev

# Terminal 2 – React front-end
cd client
npm run dev
```

The React dev server (<http://localhost:3000>) proxies API calls to the Express
backend (<http://localhost:5000>).

## Deploying / production builds

- **Backend**: deploy `server/server.js` to your preferred Node hosting provider
  after running `npm install --production`. Set environment variables:
  - `PORT` – optional, defaults to `5000`
  - `PYTHON_BIN` – path to the Python interpreter that has the dependencies
- **Front-end**: run `npm run build` in `client/` and serve the generated
  `dist/` directory via any static host (Netlify, Vercel, Azure Static Web Apps,
  etc.)

Ensure the Python environment on your server has access to the trained model
files under `ml/models/`.

## Environment variables

| Name        | Default | Purpose                                      |
| ----------- | ------- | -------------------------------------------- |
| `PORT`      | `5000`  | Express server port                          |
| `PYTHON_BIN`| `python`| Python executable used for inference script  |

## Dataset assumptions

The training script automatically detects the label column by looking for
variants of `disposition`. All numeric columns (with at least 50% observed data)
become features. Adjust `TARGET_CANDIDATES` or `MIN_VALID_FRACTION` in
`ml/model.py` if your CSV schema differs significantly.

## Next steps

- Add unit tests for the Python preprocessing logic.
- Extend `/metadata` to expose feature descriptions from a curated YAML/JSON
  file.
- Harden security (validation, request limits, audit logging) ahead of
  deployment.
