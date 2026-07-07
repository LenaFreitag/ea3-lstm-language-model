document.addEventListener("DOMContentLoaded", async () => {
  await tf.setBackend("webgl");
  await tf.ready();

  console.log("TensorFlow.js backend:", tf.getBackend());

  const loadDataButton = document.getElementById("loadDataButton");
  const trainModelButton = document.getElementById("trainModelButton");
  const downloadModelButton = document.getElementById("downloadModelButton");
  const loadModelButton = document.getElementById("loadModelButton");

  const predictButton = document.getElementById("predictButton");
  const nextButton = document.getElementById("nextButton");
  const autoButton = document.getElementById("autoButton");
  const stopButton = document.getElementById("stopButton");
  const resetButton = document.getElementById("resetButton");

  const dataInfo = document.getElementById("dataInfo");
  const trainingInfo = document.getElementById("trainingInfo");
  const predictionList = document.getElementById("predictionList");
  const promptInput = document.getElementById("promptInput");
  const modelStatusBadge = document.getElementById("modelStatusBadge");

  function setStatusBadge(text, type) {
    modelStatusBadge.textContent = text;
    modelStatusBadge.className = `status-badge status-${type}`;
  }

  function renderDataInfo(dataset) {
    dataInfo.innerHTML = `
      <strong>Daten erfolgreich geladen.</strong><br>
      Sätze im Korpus: ${dataset.sentences.length}<br>
      Wörter im Text: ${dataset.tokens.length}<br>
      Ursprüngliche Wörter im Text: ${dataset.originalTokens.length}<br>
      Dictionary-Größe: ${dataset.vocabulary.length}<br>
      Mindesthäufigkeit im Dictionary: ${DATA_CONFIG.minWordFrequency}<br>
      Seltene Wörter als &lt;unk&gt; zusammengefasst: ${DATA_CONFIG.minWordFrequency > 1 ? "ja" : "nein"}<br>
      Trainingspaare gesamt: ${dataset.inputSequences.length}<br>
      Trainingspaare Training: ${dataset.trainInputSequences.length}<br>
      Trainingspaare Test: ${dataset.testInputSequences.length}<br>
      Sequenzlänge: ${DATA_CONFIG.sequenceLength}<br>
      Train-Input-Tensor: [${dataset.trainXs.shape.join(", ")}]<br>
      Train-Output-Tensor: [${dataset.trainYs.shape.join(", ")}]<br>
      Test-Input-Tensor: [${dataset.testXs.shape.join(", ")}]<br>
      Test-Output-Tensor: [${dataset.testYs.shape.join(", ")}]
    `;
  }

  function enablePredictionButtons() {
    predictButton.disabled = false;
    nextButton.disabled = false;
    autoButton.disabled = false;
    stopButton.disabled = true;
  }

  function enableDevelopmentButtons() {
    trainModelButton.disabled = false;
    downloadModelButton.disabled = false;
  }

  function setDefaultPrompt() {
    promptInput.value = "die bundesregierung will mit neuen maßnahmen";
  }

  async function loadData() {
    dataInfo.textContent = "Daten werden geladen und vorbereitet...";

    const dataset = await prepareDataset();

    renderDataInfo(dataset);
    trainModelButton.disabled = false;

    return dataset;
  }

  async function loadProjectModelAndEvaluate() {
    trainingInfo.textContent = "Vortrainiertes Modell wird aus dem Projektordner geladen...";

    await loadLanguageModelFromProject();

    trainingInfo.innerHTML = `
      <strong>Vortrainiertes Modell erfolgreich geladen.</strong><br>
      Quelle: <code>models/ea3-lstm-language-model.json</code><br>
      Architektur: 2 LSTM-Layer mit je ${MODEL_CONFIG.lstmUnits} Units<br>
      Embedding-Dimension: ${MODEL_CONFIG.embeddingDim}<br>
      Lernrate: ${MODEL_CONFIG.learningRate}<br>
      Batch Size: ${MODEL_CONFIG.batchSize}<br>
      Epochen des finalen Laufs: ${MODEL_CONFIG.epochs}
    `;

    const accuracies = await evaluateTopKAccuracy(languageModel, datasetState);
    updateMetricsTable(accuracies);
    
    const finalHistory = await loadFinalTrainingHistory();
    updateLossChart(finalHistory);

    enablePredictionButtons();
    enableDevelopmentButtons();
  }

  async function loadLanguageModelFromProject() {
    languageModel = await tf.loadLayersModel(
      "models/ea3-lstm-language-model.json"
    );
  
    const modelOutputSize = languageModel.outputs[0].shape[1];
    const dictionarySize = datasetState.vocabulary.length;
  
    if (modelOutputSize !== dictionarySize) {
      throw new Error(
        `Modell und Dictionary passen nicht zusammen. Modell-Output: ${modelOutputSize}, Dictionary: ${dictionarySize}. Bitte mit dem aktuellen Korpus neu trainieren und exportieren.`
      );
    }
  
    languageModel.compile({
      optimizer: tf.train.adam(MODEL_CONFIG.learningRate),
      loss: "categoricalCrossentropy",
      metrics: ["accuracy"],
    });
  
    return languageModel;
  }

  async function initializeApplication() {
    try {
      setStatusBadge("Initialisierung läuft", "loading");
      predictionList.textContent = "Daten und Modell werden geladen.";

      await loadData();
      await loadProjectModelAndEvaluate();
      document.getElementById("finalEpochsValue").textContent = MODEL_CONFIG.epochs;

      setDefaultPrompt();
      await runPrediction();

      setStatusBadge("Modell bereit", "ready");
    } catch (error) {
      console.error(error);

      setStatusBadge("Fehler beim Laden", "error");

      dataInfo.innerHTML = `
        <strong>Initialisierung fehlgeschlagen.</strong><br>
        ${error.message}
      `;

      trainingInfo.innerHTML = `
        <strong>Hinweis:</strong><br>
        Prüfen Sie, ob <code>data/corpus.txt</code>, die Modelldatei und die Weight-Datei
        korrekt im Projekt liegen und die Seite über einen lokalen Server geöffnet wurde.
      `;

      predictionList.textContent = "Initialisierung fehlgeschlagen.";
    }
  }

  loadDataButton.addEventListener("click", async () => {
    try {
      await loadData();
    } catch (error) {
      console.error(error);

      dataInfo.innerHTML = `
        <strong>Fehler beim Laden der Daten.</strong><br>
        ${error.message}
      `;
    }
  });

  trainModelButton.addEventListener("click", async () => {
    try {
      trainModelButton.disabled = true;
      loadDataButton.disabled = true;

      trainingInfo.textContent = "Modell wird erstellt und trainiert...";

      await trainLanguageModel(datasetState);

      updateLossChart(trainingHistory);

      const accuracies = await evaluateTopKAccuracy(languageModel, datasetState);
      updateMetricsTable(accuracies);

      trainingInfo.innerHTML = `
        <strong>Training abgeschlossen.</strong><br>
        Epochen: ${MODEL_CONFIG.epochs}<br>
        Batch Size: ${MODEL_CONFIG.batchSize}<br>
        Lernrate: ${MODEL_CONFIG.learningRate}<br>
        LSTM Units je Layer: ${MODEL_CONFIG.lstmUnits}<br>
        Embedding-Dimension: ${MODEL_CONFIG.embeddingDim}
      `;

      loadDataButton.disabled = false;
      trainModelButton.disabled = false;
      downloadModelButton.disabled = false;

      enablePredictionButtons();
      setStatusBadge("Modell bereit", "ready");
    } catch (error) {
      console.error(error);

      trainingInfo.innerHTML = `
        <strong>Fehler beim Training.</strong><br>
        ${error.message}
      `;

      loadDataButton.disabled = false;
      trainModelButton.disabled = false;
      setStatusBadge("Trainingsfehler", "error");
    }
  });

  downloadModelButton.addEventListener("click", async () => {
    try {
      trainingInfo.textContent = "Modell wird exportiert...";

      await downloadLanguageModel();
      downloadTrainingHistory();

      trainingInfo.innerHTML = `
        <strong>Modell wurde als Dateien exportiert.</strong><br>
        Die exportierten Dateien können in den Projektordner <code>models/</code> gelegt werden.
      `;
    } catch (error) {
      console.error(error);

      trainingInfo.innerHTML = `
        <strong>Fehler beim Exportieren des Modells.</strong><br>
        ${error.message}
      `;
    }
  });

  loadModelButton.addEventListener("click", async () => {
    try {
      if (!datasetState.vocabulary || datasetState.vocabulary.length === 0) {
        await loadData();
      }

      await loadProjectModelAndEvaluate();
      setDefaultPrompt();
      await runPrediction();

      setStatusBadge("Modell bereit", "ready");
    } catch (error) {
      console.error(error);

      trainingInfo.innerHTML = `
        <strong>Fehler beim Laden des Projektmodells.</strong><br>
        ${error.message}
      `;

      setStatusBadge("Ladefehler", "error");
    }
  });

  predictButton.addEventListener("click", async () => {
    await runPrediction();
  });

  nextButton.addEventListener("click", async () => {
    await acceptBestPrediction();
  });

  autoButton.addEventListener("click", async () => {
    await startAutoPrediction(10);
  });

  stopButton.addEventListener("click", () => {
    stopAutoPrediction();
  });

  resetButton.addEventListener("click", async () => {
    await resetPredictionState();
  });

  await initializeApplication();
});