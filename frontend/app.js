const form = document.getElementById("prediction-form");
const button = document.getElementById("predict-button");
const formError = document.getElementById("form-error");
const resultCard = document.getElementById("result-card");
const predictionResult = document.getElementById("prediction-result");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  formError.hidden = true;
  formError.textContent = "";
  resultCard.hidden = true;

  const inputs = Array.from(form.querySelectorAll("input"));
  const payload = {};
  let missingField = false;

  inputs.forEach((input) => {
    input.classList.remove("invalid");

    if (input.value.trim() === "") {
      input.classList.add("invalid");
      missingField = true;
      return;
    }

    const value = Number(input.value);

    if (!Number.isFinite(value)) {
      input.classList.add("invalid");
      missingField = true;
      return;
    }

    payload[input.name] = value;
  });

  if (missingField) {
    formError.textContent = "Complete all ten measurements with finite numerical values.";
    formError.hidden = false;
    return;
  }

  button.disabled = true;
  button.textContent = "Predicting…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "The prediction request failed.");
    }

    predictionResult.textContent = data.label;
    resultCard.className = `result-card ${data.label.toLowerCase()}`;
    resultCard.hidden = false;
  } catch (error) {
    formError.textContent = `API error: ${error.message}`;
    formError.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Predict";
  }
});
