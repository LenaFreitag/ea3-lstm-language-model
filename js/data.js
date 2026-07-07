const DATA_CONFIG = {
  sequenceLength: 5,
  minWordFrequency: 1,
  vocabularyLimit: 4000,
  trainSplit: 0.8,
};

let datasetState = {
  rawText: "",
  sentences: [],
  sentenceTokens: [],
  tokens: [],
  vocabulary: [],
  wordToIndex: {},
  indexToWord: {},
  wordCounts: {},
  inputSequences: [],
  outputLabels: [],
  trainInputSequences: [],
  trainOutputLabels: [],
  testInputSequences: [],
  testOutputLabels: [],
  trainXs: null,
  trainYs: null,
  testXs: null,
  testYs: null,
};

async function loadCorpusText(path = "data/corpus_cleaned.txt") {
  const response = await fetch(path);

  if (!response.ok) {
    throw new Error("Der Textkorpus konnte nicht geladen werden.");
  }

  return await response.text();
}

function splitIntoSentences(text) {
  return text
    .toLowerCase()
    .split(/[.!?]+/)
    .map(sentence => sentence.trim())
    .filter(sentence => sentence.length > 0);
}

function tokenizeSentence(sentence) {
  return sentence
    .replace(/[,;:()"„“]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(token => token.length > 0);
}

function buildVocabulary(tokens, minWordFrequency = 1, vocabularyLimit = null) {
  const wordCounts = {};

  tokens.forEach(token => {
    wordCounts[token] = (wordCounts[token] || 0) + 1;
  });

  const vocabulary = Object.entries(wordCounts)
    .filter(([, count]) => count >= minWordFrequency)
    .sort((a, b) => {
      if (b[1] !== a[1]) {
        return b[1] - a[1];
      }

      return a[0].localeCompare(b[0], "de");
    })
    .map(([word]) => word);

  if (vocabularyLimit && vocabulary.length > vocabularyLimit - 1) {
    vocabulary.length = vocabularyLimit - 1;
  }

  if (!vocabulary.includes("<unk>")) {
    vocabulary.push("<unk>");
  }

  const wordToIndex = {};
  const indexToWord = {};

  vocabulary.forEach((word, index) => {
    wordToIndex[word] = index;
    indexToWord[index] = word;
  });

  return {
    vocabulary,
    wordToIndex,
    indexToWord,
    wordCounts,
  };
}

function replaceRareTokensWithUnknown(sentenceTokens, wordCounts, minWordFrequency) {
  return sentenceTokens.map(tokens => {
    return tokens.map(token => {
      if (wordCounts[token] >= minWordFrequency) {
        return token;
      }

      return "<unk>";
    });
  });
}

function createTrainingPairsFromSentences(sentenceTokens, wordToIndex, sequenceLength) {
  const inputSequences = [];
  const outputLabels = [];

  sentenceTokens.forEach(tokens => {
    if (tokens.length <= sequenceLength) {
      return;
    }

    for (let i = 0; i < tokens.length - sequenceLength; i++) {
      const inputWords = tokens.slice(i, i + sequenceLength);
      const outputWord = tokens[i + sequenceLength];

      const inputIndexes = inputWords.map(word => wordToIndex[word]);
      const outputIndex = wordToIndex[outputWord];

      if (
        inputIndexes.every(index => index !== undefined) &&
        outputIndex !== undefined
      ) {
        inputSequences.push(inputIndexes);
        outputLabels.push(outputIndex);
      }
    }
  });

  return {
    inputSequences,
    outputLabels,
  };
}

async function prepareDataset() {
  if (datasetState.trainXs) {
    datasetState.trainXs.dispose();
  }

  if (datasetState.trainYs) {
    datasetState.trainYs.dispose();
  }

  if (datasetState.testXs) {
    datasetState.testXs.dispose();
  }

  if (datasetState.testYs) {
    datasetState.testYs.dispose();
  }

  const rawText = await loadCorpusText();
  
  const sentences = splitIntoSentences(rawText);
  const originalSentenceTokens = sentences.map(sentence => tokenizeSentence(sentence));
  const originalTokens = originalSentenceTokens.flat();
  
  const {
    vocabulary,
    wordToIndex,
    indexToWord,
    wordCounts,
  } = buildVocabulary(
    originalTokens,
    DATA_CONFIG.minWordFrequency,
    DATA_CONFIG.vocabularyLimit
  );
  
  const sentenceTokens = replaceRareTokensWithUnknown(
    originalSentenceTokens,
    wordCounts,
    DATA_CONFIG.minWordFrequency
  );
  
  const tokens = sentenceTokens.flat();
  
  const {
    inputSequences,
    outputLabels,
  } = createTrainingPairsFromSentences(
    sentenceTokens,
    wordToIndex,
    DATA_CONFIG.sequenceLength
  );

  const {
    trainInputSequences,
    trainOutputLabels,
    testInputSequences,
    testOutputLabels,
  } = splitTrainingPairs(
    inputSequences,
    outputLabels,
    DATA_CONFIG.trainSplit
  );

  const trainTensors = createTrainingTensors(
    trainInputSequences,
    trainOutputLabels,
    vocabulary.length
  );

  const testTensors = createTrainingTensors(
    testInputSequences,
    testOutputLabels,
    vocabulary.length
  );

  datasetState = {
    rawText,
    sentences,
    originalSentenceTokens,
    originalTokens,
    sentenceTokens,
    tokens,
    vocabulary,
    wordToIndex,
    indexToWord,
    wordCounts,
    inputSequences,
    outputLabels,
    trainInputSequences,
    trainOutputLabels,
    testInputSequences,
    testOutputLabels,
    trainXs: trainTensors.xs,
    trainYs: trainTensors.ys,
    testXs: testTensors.xs,
    testYs: testTensors.ys,
  };

  return datasetState;
}

function createTrainingTensors(inputSequences, outputLabels, vocabularySize) {
  const xs = tf.tensor2d(inputSequences, [
    inputSequences.length,
    DATA_CONFIG.sequenceLength,
  ], "int32");

  const ys = tf.oneHot(
    tf.tensor1d(outputLabels, "int32"),
    vocabularySize
  );

  return {
    xs,
    ys,
  };
}

function splitTrainingPairs(inputSequences, outputLabels, trainSplit = 0.8) {
  const indices = inputSequences.map((_, index) => index);

  // Zufällige Reihenfolge
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }

  const trainSize = Math.floor(indices.length * trainSplit);

  const trainIndices = indices.slice(0, trainSize);
  const testIndices = indices.slice(trainSize);

  return {
    trainInputSequences: trainIndices.map(index => inputSequences[index]),
    trainOutputLabels: trainIndices.map(index => outputLabels[index]),
    testInputSequences: testIndices.map(index => inputSequences[index]),
    testOutputLabels: testIndices.map(index => outputLabels[index]),
  };
}