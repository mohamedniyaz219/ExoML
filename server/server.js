import cors from "cors";
import dotenv from "dotenv";
import express from "express";
import { spawn } from "child_process";
import fs from "fs";
import path from "path";
import url from "url";

dotenv.config();

const app = express();
const __filename = url.fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT || 5000;
const PYTHON_BIN = process.env.PYTHON_BIN || "python";
const ML_DIR = path.join(__dirname, "..", "ml");
const MODEL_PATH = path.join(ML_DIR, "models", "exoplanet_model.joblib");
const METADATA_PATH = path.join(ML_DIR, "models", "model_metadata.json");
const PREDICT_SCRIPT = path.join(ML_DIR, "predict.py");

app.use(cors());
app.use(express.json({ limit: "1mb" }));

function loadMetadata() {
  if (!fs.existsSync(METADATA_PATH)) {
    return null;
  }
  const raw = fs.readFileSync(METADATA_PATH, "utf-8");
  return JSON.parse(raw);
}

let metadataCache = loadMetadata();

app.get("/metadata", (req, res) => {
  metadataCache = metadataCache || loadMetadata();
  if (!metadataCache) {
    return res.status(503).json({
      error:
        "Model metadata not found. Train the model and restart the server.",
    });
  }
  return res.json(metadataCache);
});

app.post("/predict", async (req, res) => {
  metadataCache = metadataCache || loadMetadata();
  if (!metadataCache) {
    return res.status(503).json({
      error: "Model not ready. Train the model before requesting predictions.",
    });
  }

  if (!fs.existsSync(MODEL_PATH)) {
    return res.status(503).json({
      error: "Model file missing. Run the training pipeline first.",
    });
  }

  const featurePayload = req.body;
  if (!featurePayload || typeof featurePayload !== "object") {
    return res
      .status(400)
      .json({ error: "Request body must be a JSON object." });
  }

  try {
    const prediction = await runPythonPredictor(featurePayload);
    return res.json(prediction);
  } catch (error) {
    console.error("Prediction error", error);
    return res.status(500).json({
      error: "Prediction failed.",
      details: error.message || error,
    });
  }
});

function runPythonPredictor(payload) {
  return new Promise((resolve, reject) => {
    const processArgs = [
      PREDICT_SCRIPT,
      "--model",
      MODEL_PATH,
      "--metadata",
      METADATA_PATH,
    ];
    const child = spawn(PYTHON_BIN, processArgs, {
      stdio: ["pipe", "pipe", "pipe"],
    });

    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (data) => {
      stdout += data.toString();
    });

    child.stderr.on("data", (data) => {
      stderr += data.toString();
    });

    child.on("error", (error) => {
      reject(error);
    });

    child.on("close", (code) => {
      if (code !== 0) {
        return reject(
          new Error(stderr || `Python script exited with code ${code}`)
        );
      }
      try {
        const parsed = JSON.parse(stdout.trim());
        resolve(parsed);
      } catch (parseError) {
        reject(parseError);
      }
    });

    child.stdin.write(JSON.stringify(payload));
    child.stdin.end();
  });
}

app.listen(PORT, () => {
  console.log(`Server listening on port ${PORT}`);
});
