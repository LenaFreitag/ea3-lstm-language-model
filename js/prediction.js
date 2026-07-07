let lastPredictions = [];
let autoPredictionInterval = null;
let autoPredictionActive = false;

function getPromptTokensFromInput() {
  const promptInput = document.getElementById("promptInput");
  return tokenizeSentence(promptInput.value);
}

function selectGeneratedPrediction(predictions, promptTokens) {
  if (!predictions || predictions.length === 0) {
    return null;
  }

  return predictions[0];
}

function preparePromptTokens(promptText) {
  const tokens = tokenizeSentence(promptText);

  if (tokens.length < DATA_CONFIG.sequenceLength) {
    throw new Error(
      `Bitte geben Sie mindestens ${DATA_CONFIG.sequenceLength} Wörter ein.`
    );
  }

  const lastTokens = tokens.slice(-DATA_CONFIG.sequenceLength);

  const mappedTokens = lastTokens.map(word => {
    if (datasetState.wordToIndex[word] !== undefined) {
      return word;
    }

    return "<unk>";
  });

  return mappedTokens;
}

async function predictNextWords(promptText, topK = 10, temperature = 0.6) {
  if (!languageModel) {
    throw new Error("Es wurde noch kein Modell trainiert oder geladen.");
  }

  const promptTokens = preparePromptTokens(promptText);
  const inputIndexes = promptTokens.map(word => datasetState.wordToIndex[word]);

  // 1. Vorhersage holen innerhalb von tf.tidy
  const rawPredictions = tf.tidy(() => {
    const inputTensor = tf.tensor2d([inputIndexes], [1, DATA_CONFIG.sequenceLength], "int32");
    return languageModel.predict(inputTensor);
  });

  // 2. Daten SOFORT in ein normales JS-Array kopieren
  const dataArray = await rawPredictions.data();
  const probabilities = Array.from(dataArray); 
  
  // 3. Tensor direkt danach sauber löschen
  rawPredictions.dispose();

  // === DEBUG-LOGGING START ===
  console.log("=== DIAGNOSE START ===");
  console.log("Eingegebener Text:", promptText);
  console.log("Input Indizes für das Modell:", inputIndexes);
  console.log("Länge des Ergebnis-Arrays:", probabilities.length);
  console.log("Höchster Vorhersagewert in den Rohdaten:", Math.max(...probabilities));
  
  // Wir filtern die Top 3 Indizes heraus, die die absolut höchsten Werte von der GPU haben
  const topIndices = probabilities
    .map((p, i) => ({ probability: p, index: i, word: datasetState.indexToWord[i] }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 3);
  console.log("Die echten Top-3 aus der GPU (vor Temperature):", topIndices);
  console.log("=== DIAGNOSE END ===");
  // === DEBUG-LOGGING END ===

  // 4. Sichere Skalierung via Temperature
  const epsilon = 1e-7;
  const expProbabilities = probabilities.map(p => {
    if (p < epsilon) return 0;
    return Math.pow(p, 1 / temperature);
  });

  const sumExp = expProbabilities.reduce((a, b) => a + b, 0);
  const scaledProbabilities = sumExp > 0 
    ? expProbabilities.map(p => p / sumExp) 
    : probabilities;

  // 5. Zuordnung zu Wörtern und Sortierung für die UI
  const sortedPredictions = scaledProbabilities
    .map((probability, index) => ({
      word: datasetState.indexToWord[index],
      index,
      probability,
    }))
    .filter(prediction => prediction.word !== "<unk>")
    .sort((a, b) => b.probability - a.probability)
    .slice(0, topK);

  lastPredictions = sortedPredictions;
  return sortedPredictions;
}

async function scorePromptText(promptText) {
  if (!languageModel) {
    throw new Error("Es wurde noch kein Modell trainiert oder geladen.");
  }

  const promptTokens = preparePromptTokens(promptText);
  const inputIndexes = promptTokens.map(word => datasetState.wordToIndex[word]);
  const inputTensor = tf.tensor2d([inputIndexes], [1, DATA_CONFIG.sequenceLength], "int32");

  const predictionTensor = languageModel.predict(inputTensor);
  const probabilities = await predictionTensor.data();

  inputTensor.dispose();
  predictionTensor.dispose();

  return probabilities.reduce((best, probability, index) => {
    if (probability > best.probability) {
      return {
        word: datasetState.indexToWord[index],
        probability,
      };
    }

    return best;
  }, {
    word: null,
    probability: -Infinity,
  });
}

function renderPredictions(predictions) {
  const predictionList = document.getElementById("predictionList");

  if (!predictions || predictions.length === 0) {
    predictionList.textContent = "Keine Vorhersage vorhanden.";
    return;
  }

  predictionList.innerHTML = "";

  predictions.forEach(prediction => {
    const button = document.createElement("button");
    button.className = "prediction-item";

    const probabilityPercent = (prediction.probability * 100).toFixed(2);

    button.textContent = `${prediction.word} (${probabilityPercent} %)`;

    button.addEventListener("click", () => {
      appendWordToPrompt(prediction.word);
      runPrediction();
    });

    predictionList.appendChild(button);
  });
}

function appendWordToPrompt(word) {
  if (word === "<unk>") {
    return;
  }

  const promptInput = document.getElementById("promptInput");
  const currentText = promptInput.value.trim();

  promptInput.value = `${currentText} ${word}`.trim();
}

async function runPrediction() {
  const promptInput = document.getElementById("promptInput");
  const predictionList = document.getElementById("predictionList");

  try {
    predictionList.textContent = "Vorhersage wird berechnet...";

    const predictions = await predictNextWords(promptInput.value, 10);

    renderPredictions(predictions);
  } catch (error) {
    console.error(error);
    predictionList.textContent = error.message;
  }
}

async function acceptBestPrediction() {
  const promptTokens = getPromptTokensFromInput();

  if (!lastPredictions || lastPredictions.length === 0) {
    await runPrediction();
  }

  if (lastPredictions.length > 0) {
    const nextPrediction = selectGeneratedPrediction(lastPredictions, promptTokens);

    if (!nextPrediction) {
      return;
    }

    appendWordToPrompt(nextPrediction.word);
    await runPrediction();
  }
}

function startAutoPrediction(maxWords = 10) {
  let generatedWords = 0;

  const autoButton = document.getElementById("autoButton");
  const stopButton = document.getElementById("stopButton");

  if (autoPredictionActive) {
    return;
  }

  autoPredictionActive = true;

  autoButton.disabled = true;
  stopButton.disabled = false;

  const runStep = async () => {
    if (!autoPredictionActive) {
      return;
    }

    if (generatedWords >= maxWords) {
      stopAutoPrediction();
      return;
    }

    await acceptBestPrediction();
    generatedWords += 1;

    if (autoPredictionActive) {
      autoPredictionInterval = window.setTimeout(runStep, 700);
    }
  };

  autoPredictionInterval = window.setTimeout(runStep, 700);
}

function stopAutoPrediction() {
  const autoButton = document.getElementById("autoButton");
  const stopButton = document.getElementById("stopButton");

  if (autoPredictionInterval) {
    clearTimeout(autoPredictionInterval);
    autoPredictionInterval = null;
  }

  autoPredictionActive = false;

  autoButton.disabled = false;
  stopButton.disabled = true;
}

async function resetPredictionState() {
  stopAutoPrediction();

  lastPredictions = [];

  const promptInput = document.getElementById("promptInput");
  const predictionList = document.getElementById("predictionList");

  promptInput.value = "";
  predictionList.textContent = languageModel
    ? "Zurückgesetzt. Bitte einen neuen Satz eingeben."
    : "Zurückgesetzt. Modell noch nicht geladen.";
}

async function comparePrompts() {
  const prompts = [
    "nach angaben der polizei wurde",
    "die bundesregierung will mit neuen",
    "experten warnen vor den folgen",
    "in deutschland sollen neue regeln"
  ];

  for (const prompt of prompts) {
    const predictions = await predictNextWords(prompt, 5);
    console.log(
      prompt,
      "=>",
      predictions.map(p => `${p.word} (${(p.probability * 100).toFixed(2)}%)`).join(", ")
    );
  }
}