import { useEffect, useMemo, useState } from "react";

const API_BASE = ""; // Same origin thanks to Vite proxy in development.

function formatLabel(featureName) {
  return featureName
    .replace(/_/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

function buildEmptyForm(featureNames) {
  return featureNames.reduce((acc, name) => {
    acc[name] = "";
    return acc;
  }, {});
}

export default function App() {
  const [featureNames, setFeatureNames] = useState([]);
  const [formState, setFormState] = useState({});
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [probabilities, setProbabilities] = useState({});
  const [error, setError] = useState(null);
  const [missingFeatures, setMissingFeatures] = useState([]);

  useEffect(() => {
    async function fetchMetadata() {
      try {
        const response = await fetch(`${API_BASE}/metadata`);
        if (!response.ok) {
          throw new Error(
            "Model metadata is unavailable. Train the model first."
          );
        }
        const metadata = await response.json();
        if (!metadata.feature_names?.length) {
          throw new Error("Metadata does not list any feature names.");
        }
        setFeatureNames(metadata.feature_names);
        setFormState(buildEmptyForm(metadata.feature_names));
      } catch (err) {
        console.error(err);
        setError(err.message || "Failed to load metadata.");
      }
    }

    fetchMetadata();
  }, []);

  const isFormReady = useMemo(() => featureNames.length > 0, [featureNames]);

  function handleChange(feature, value) {
    setFormState((prev) => ({ ...prev, [feature]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setError(null);
    setPrediction(null);
    setProbabilities({});
    setMissingFeatures([]);
    setLoading(true);

    const payload = {};
    for (const feature of featureNames) {
      const rawValue = formState[feature];
      if (rawValue === "" || rawValue === null || rawValue === undefined) {
        payload[feature] = null;
        continue;
      }
      const numericValue = Number(rawValue);
      payload[feature] = Number.isFinite(numericValue)
        ? numericValue
        : rawValue;
    }

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const message = await response.text();
        throw new Error(message || "Prediction request failed.");
      }

      const result = await response.json();
      setPrediction(result.prediction);
      setProbabilities(result.probabilities || {});
      setMissingFeatures(result.missing_features || []);
    } catch (err) {
      console.error(err);
      setError(err.message || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  }

  const resultItems = useMemo(() => {
    return Object.entries(probabilities).sort(([, a], [, b]) => b - a);
  }, [probabilities]);

  return (
    <div className="app-shell">
      <header>
        <h1>Exoplanet Candidate Classifier</h1>
        <p>
          Provide observation parameters from Kepler, K2, or TESS catalogues to
          estimate whether the object is a confirmed exoplanet, a candidate, or
          a false positive.
        </p>
      </header>

      {!isFormReady && !error && <p>Loading feature metadata…</p>}

      {error && <div className="alert">{error}</div>}

      {isFormReady && (
        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            {featureNames.map((feature) => (
              <div className="form-group" key={feature}>
                <label htmlFor={feature}>{formatLabel(feature)}</label>
                <input
                  id={feature}
                  type="number"
                  step="any"
                  value={formState[feature] ?? ""}
                  onChange={(event) =>
                    handleChange(feature, event.target.value)
                  }
                  placeholder="Enter a numeric value"
                />
              </div>
            ))}
          </div>
          <button type="submit" disabled={loading}>
            {loading ? "Predicting..." : "Predict"}
          </button>
        </form>
      )}

      {prediction && (
        <section className="results">
          <h2>Prediction</h2>
          <p>
            Likely class: <strong>{prediction}</strong>
          </p>

          {missingFeatures.length > 0 && (
            <div className="alert">
              Some features were missing and imputed:{" "}
              {missingFeatures.join(", ")}
            </div>
          )}

          {resultItems.length > 0 && (
            <div className="probabilities">
              {resultItems.map(([label, probability]) => (
                <div className="probability-bar" key={label}>
                  <div
                    className="probability-fill"
                    style={{ width: `${(probability * 100).toFixed(1)}%` }}
                  />
                  <span>
                    {label} &bull; {(probability * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
