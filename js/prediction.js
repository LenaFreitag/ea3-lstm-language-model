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

async function predictNextWords(promptText, topK = 10, temperature = 0.6) { // ← Temperature als Parameter
  if (!languageModel) {
    throw new Error("Es wurde noch kein Modell trainiert oder geladen.");
  }

  const promptTokens = preparePromptTokens(promptText);
  const inputIndexes = promptTokens.map(word => datasetState.wordToIndex[word]);
  const inputTensor = tf.tensor2d([inputIndexes], [1, DATA_CONFIG.sequenceLength], "int32");

  const predictionTensor = languageModel.predict(inputTensor);
  const probabilities = await predictionTensor.data();

  // --- NEU: Temperature-Skalierung anwenden ---
  // Transformiert die Wahrscheinlichkeiten, um Dominanz von "die" zu brechen
  const expProbabilities = Array.from(probabilities).map(p => Math.exp(Math.log(p + 1e-7) / temperature));
  const sumExp = expProbabilities.reduce((a, b) => a + b, 0);
  const scaledProbabilities = expProbabilities.map(p => p / sumExp);
  // ---------------------------------------------

  const sortedPredictions = scaledProbabilities // ← Hier die skalierten Werte nutzen
    .map((probability, index) => ({
      word: datasetState.indexToWord[index],
      index,
      probability,
    }))
    .filter(prediction => prediction.word !== "<unk>")
    .sort((a, b) => b.probability - a.probability)
    .slice(0, topK);

  inputTensor.dispose();
  predictionTensor.dispose();

  lastPredictions = sortedPredictions;
  return sortedPredictions;
}

async function getBestExamplePrompts(limit = 2, sampleSize = 200) {
  if (!languageModel || !datasetState.trainInputSequences || datasetState.trainInputSequences.length === 0) {
    return [];
  }

  const candidates = [];
  const seenPrompts = new Set();
  const maxCandidates = Math.min(sampleSize, datasetState.trainInputSequences.length);

  for (let i = 0; i < datasetState.trainInputSequences.length && candidates.length < maxCandidates; i += 1) {
    const inputSequence = datasetState.trainInputSequences[i];
    const outputLabel = datasetState.trainOutputLabels[i];
    const promptWords = inputSequence.map(index => datasetState.indexToWord[index]);
    const nextWord = datasetState.indexToWord[outputLabel];

    if (!promptWords.length || promptWords.includes("<unk>") || nextWord === "<unk>") {
      continue;
    }

    const prompt = promptWords.join(" ");

    if (seenPrompts.has(prompt)) {
      continue;
    }

    seenPrompts.add(prompt);
    candidates.push({ prompt, inputSequence, outputLabel, nextWord });
  }

  if (candidates.length === 0) {
    return [];
  }

  const inputTensor = tf.tensor2d(
    candidates.map(candidate => candidate.inputSequence),
    [candidates.length, DATA_CONFIG.sequenceLength],
    "int32"
  );

  const predictionTensor = languageModel.predict(inputTensor);
  const probabilities = await predictionTensor.data();
  const vocabularySize = datasetState.vocabulary.length;

  inputTensor.dispose();
  predictionTensor.dispose();

  return candidates
    .map((candidate, index) => ({
      prompt: candidate.prompt,
      nextWord: candidate.nextWord,
      score: probabilities[index * vocabularySize + candidate.outputLabel],
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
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

  promptInput.value = "die bundesregierung will mit neuen maßnahmen";
  predictionList.textContent = "Zurückgesetzt. Vorhersage wird neu berechnet...";

  if (languageModel) {
    await runPrediction();
  } else {
    predictionList.textContent = "Zurückgesetzt. Modell noch nicht geladen.";
  }
}

function showGoodExamplePrompts(count = 20) {
  for (let i = 0; i < Math.min(count, datasetState.trainInputSequences.length); i++) {
    const prompt = datasetState.trainInputSequences[i]
      .map(index => datasetState.indexToWord[index])
      .join(" ");

    const nextWord = datasetState.indexToWord[datasetState.trainOutputLabels[i]];

    console.log(`${prompt} → ${nextWord}`);
  }
};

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