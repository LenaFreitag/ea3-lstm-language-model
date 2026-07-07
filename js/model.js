const MODEL_CONFIG = {
  embeddingDim: 64,
  lstmUnits: 100,
  learningRate: 0.101,
  batchSize: 32,
  epochs: 8,
  dropout: 0.2,
  recurrentDropout: 0.1,
};

let languageModel = null;
let trainingHistory = {
  loss: [],
  valLoss: [],
};

function createLanguageModel(vocabularySize, sequenceLength) {
  const model = tf.sequential();

  model.add(tf.layers.embedding({
    inputDim: vocabularySize,
    outputDim: MODEL_CONFIG.embeddingDim,
    inputLength: sequenceLength,
  }));

  // Erster LSTM-Layer:
  // returnSequences: true, weil danach noch ein zweiter LSTM-Layer kommt.
  model.add(tf.layers.lstm({
    units: MODEL_CONFIG.lstmUnits,
    returnSequences: true,
    recurrentInitializer: "glorotNormal",
    dropout: MODEL_CONFIG.dropout,
    recurrentDropout: MODEL_CONFIG.recurrentDropout,
  }));

  // Zweiter LSTM-Layer:
  // returnSequences: false, weil danach nur noch EIN nächstes Wort vorhergesagt wird.
  model.add(tf.layers.lstm({
    units: MODEL_CONFIG.lstmUnits,
    returnSequences: false,
    recurrentInitializer: "glorotNormal",
    dropout: MODEL_CONFIG.dropout,
    recurrentDropout: MODEL_CONFIG.recurrentDropout,
  }));

  model.add(tf.layers.dense({
    units: vocabularySize,
    activation: "softmax",
  }));

  const optimizer = tf.train.adam(MODEL_CONFIG.learningRate);

  model.compile({
    optimizer,
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  return model;
}

async function trainLanguageModel(dataset) {
  if (!dataset.trainXs || !dataset.trainYs) {
    throw new Error("Es wurden noch keine Trainingsdaten vorbereitet.");
  }

  languageModel = createLanguageModel(
    dataset.vocabulary.length,
    DATA_CONFIG.sequenceLength
  );

  trainingHistory = {
    loss: [],
    valLoss: [],
  };

  const history = await languageModel.fit(dataset.trainXs, dataset.trainYs, {
    epochs: MODEL_CONFIG.epochs,
    batchSize: MODEL_CONFIG.batchSize,
    validationData: [dataset.testXs, dataset.testYs],
    shuffle: true,
    yieldEvery: "batch",

    callbacks: {
      onEpochEnd: async (epoch, logs) => {
        trainingHistory.loss.push(logs.loss);
        trainingHistory.valLoss.push(logs.val_loss);

        // updateLossChart(trainingHistory);

        const trainingInfo = document.getElementById("trainingInfo");

        trainingInfo.innerHTML = `
          <strong>Training läuft...</strong><br>
          Epoche: ${epoch + 1} / ${MODEL_CONFIG.epochs}<br>
          Loss: ${logs.loss.toFixed(4)}<br>
          Validation Loss: ${logs.val_loss.toFixed(4)}<br>
          Accuracy: ${logs.acc ? logs.acc.toFixed(4) : "-"}<br>
          Validation Accuracy: ${logs.val_acc ? logs.val_acc.toFixed(4) : "-"}
        `;

        await tf.nextFrame();
      },
    },
  });

  return {
    model: languageModel,
    history,
  };
}

function updateLossChart(history) {
  if (!history || !history.loss || history.loss.length === 0) {
    return;
  }

  const epochs = history.loss.map((_, index) => index + 1);

  const traces = [
    {
      x: epochs,
      y: history.loss,
      mode: "lines+markers",
      name: "Training Loss",
    },
  ];

  if (history.valLoss && history.valLoss.length > 0) {
    traces.push({
      x: history.valLoss.map((_, index) => index + 1),
      y: history.valLoss,
      mode: "lines+markers",
      name: "Test Loss",
    });
  }

  const layout = {
    title: "Loss während des Trainings",
    xaxis: {
      title: "Epoche",
    },
    yaxis: {
      title: "Categorical Cross-Entropy Loss",
    },
    margin: {
      l: 60,
      r: 30,
      t: 60,
      b: 60,
    },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
  };

  Plotly.react("lossChart", traces, layout, {
    responsive: true,
    displayModeBar: false,
  });
}

async function evaluateTopKAccuracy(model, dataset, kValues = [1, 5, 10, 20, 100]) {
  if (!model) {
    throw new Error("Es wurde noch kein Modell trainiert oder geladen.");
  }

  if (!dataset.testXs || !dataset.testOutputLabels) {
    throw new Error("Es wurden noch keine Testdaten vorbereitet.");
  }

  const predictions = model.predict(dataset.testXs);
  const predictionArray = await predictions.array();

  const results = {};

  kValues.forEach(k => {
    results[k] = 0;
  });

  predictionArray.forEach((probabilities, sampleIndex) => {
    const correctLabel = dataset.testOutputLabels[sampleIndex];

    const sortedIndexes = probabilities
      .map((probability, index) => ({ index, probability }))
      .sort((a, b) => b.probability - a.probability)
      .map(item => item.index);

    kValues.forEach(k => {
      const effectiveK = Math.min(k, sortedIndexes.length);
      const topK = sortedIndexes.slice(0, effectiveK);

      if (topK.includes(correctLabel)) {
        results[k] += 1;
      }
    });
  });

  const total = dataset.testOutputLabels.length;

  const accuracies = {};

  kValues.forEach(k => {
    accuracies[k] = results[k] / total;
  });

  predictions.dispose();

  return accuracies;
}

function updateMetricsTable(accuracies) {
  const metricsTable = document.getElementById("metricsTable");

  metricsTable.innerHTML = `
    <tr>
      <td>Top-1 Accuracy</td>
      <td>${(accuracies[1] * 100).toFixed(2)} %</td>
    </tr>
    <tr>
      <td>Top-5 Accuracy</td>
      <td>${(accuracies[5] * 100).toFixed(2)} %</td>
    </tr>
    <tr>
      <td>Top-10 Accuracy</td>
      <td>${(accuracies[10] * 100).toFixed(2)} %</td>
    </tr>
    <tr>
      <td>Top-20 Accuracy</td>
      <td>${(accuracies[20] * 100).toFixed(2)} %</td>
    </tr>
    <tr>
      <td>Top-100 Accuracy</td>
      <td>${(accuracies[100] * 100).toFixed(2)} %</td>
    </tr>
  `;
}

const MODEL_STORAGE_KEY = "localstorage://ea3-lstm-language-model";

async function saveLanguageModel() {
  if (!languageModel) {
    throw new Error("Es wurde noch kein Modell trainiert.");
  }

  const saveResult = await languageModel.save(MODEL_STORAGE_KEY);

  return saveResult;
}

async function loadLanguageModelFromProject() {
  languageModel = await tf.loadLayersModel(
    "models/ea3-lstm-language-model.json"
  );

  languageModel.compile({
    optimizer: tf.train.adam(MODEL_CONFIG.learningRate),
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"],
  });

  return languageModel;
}

async function downloadLanguageModel() {
  if (!languageModel) {
    throw new Error("Es wurde noch kein Modell trainiert.");
  }

  const saveResult = await languageModel.save("downloads://ea3-lstm-language-model");

  return saveResult;
}

async function loadFinalTrainingHistory() {
  const response = await fetch("results/final-training-history.json");

  if (!response.ok) {
    throw new Error("Der finale Trainingsverlauf konnte nicht geladen werden.");
  }

  return await response.json();
}

function downloadTrainingHistory() {
  const historyData = {
    loss: trainingHistory.loss,
    valLoss: trainingHistory.valLoss,
    config: MODEL_CONFIG,
    exportedAt: new Date().toISOString(),
  };

  const blob = new Blob(
    [JSON.stringify(historyData, null, 2)],
    { type: "application/json" }
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "final-training-history.json";
  link.click();

  URL.revokeObjectURL(url);
}