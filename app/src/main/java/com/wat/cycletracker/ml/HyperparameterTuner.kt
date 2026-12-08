package com.wat.cycletracker.ml

import java.util.Locale
import kotlin.math.abs

// ==========================================
// 1. KONFIGURACJE HIPERPARAMETRÓW MODELI
// ==========================================

data class LinearHyperparameters(
    val learningRate: Double = 0.01,
    val regularization: Double = 0.0001,
    val epochs: Int = 20
) {
    fun toReadableSummary(): String =
        "lr=${formatParam(learningRate)}, reg=${formatParam(regularization)}, epoki=$epochs"
}

data class RandomForestHyperparameters(
    val numberOfTrees: Int = 50,
    val maxDepth: Int = 4,
    val minSamplesLeaf: Int = 2
) {
    fun toReadableSummary(): String =
        "drzewa=$numberOfTrees, głęb.=$maxDepth, minLiść=$minSamplesLeaf"
}

data class GradientBoostingHyperparameters(
    val numberOfTrees: Int = 50,
    val learningRate: Double = 0.05,
    val maxDepth: Int = 2,
    val minSamplesLeaf: Int = 2
) {
    fun toReadableSummary(): String =
        "drzewa=$numberOfTrees, lr=${formatParam(learningRate)}, głęb.=$maxDepth, minLiść=$minSamplesLeaf"
}

private fun formatParam(value: Double): String {
    val text = String.format(Locale.forLanguageTag("pl-PL"), "%.4f", value)
    return text.trimEnd('0').trimEnd(',')
}

// ==========================================
// 2. WYNIKI KALIBRACJI
// ==========================================

data class ModelTuningResult<P>(
    val bestParams: P,
    val bestCvMae: Double?,
    val testedCombinations: Int,
    val cvFolds: Int,
    val wasCalibrated: Boolean
)

data class AllModelsTuningResult(
    val linear: ModelTuningResult<LinearHyperparameters>,
    val forest: ModelTuningResult<RandomForestHyperparameters>,
    val boosting: ModelTuningResult<GradientBoostingHyperparameters>
)

// ==========================================
// 3. KALIBRATOR (GRID SEARCH + WALK-FORWARD CV)
// ==========================================

/**
 * Dobiera hiperparametry dla 3 modeli ML metodą Grid Search
 * z walidacją kroczącą (expanding-window / walk-forward CV).
 *
 * Gdy przekazano [GlobalModelsBundle], kalibracja odbywa się dokładnie w trybie
 * fine-tuningu (start z modeli globalnych + adaptacja na historii użytkowniczki),
 * dzięki czemu wybrane hiperparametry i wynik CV MAE odpowiadają docelowemu modelowi.
 */
class HyperparameterTuner {

    companion object {
        // Minimum próbek w zbiorze uczącym, aby sensownie wykonać CV.
        private const val MIN_SAMPLES_FOR_CV = 5

        // Minimalna liczba próbek uczących w pierwszym oknie CV.
        private const val MIN_INITIAL_TRAIN_SIZE = 3

        // Maksymalna liczba kroków CV (ogranicza czas obliczeń na telefonie).
        private const val MAX_CV_FOLDS = 5

        // Siatki przeszukiwania (Grid Search) dobrane pod małe zbiory cykli:
        private val LINEAR_LEARNING_RATES = listOf(0.005, 0.01, 0.03)
        private val LINEAR_REGULARIZATIONS = listOf(0.0001, 0.001, 0.01)
        private val LINEAR_EPOCHS = listOf(15, 30, 50)
        private val LINEAR_FINE_TUNE_EPOCHS = listOf(5, 15, 30)

        private val FOREST_TREES = listOf(25, 50)
        private val FOREST_DEPTHS = listOf(2, 3, 4)
        private val FOREST_MIN_LEAVES = listOf(1, 2, 3)

        private val BOOSTING_TREES = listOf(25, 50, 75)
        private val BOOSTING_LEARNING_RATES = listOf(0.03, 0.05, 0.1)
        private val BOOSTING_DEPTHS = listOf(1, 2, 3)
        private const val BOOSTING_MIN_LEAF = 2
    }

    /**
     * Uruchamia kalibrację dla wszystkich trzech modeli
     * wyłącznie na przekazanym zbiorze treningowym.
     */
    fun tuneAllModels(
        trainSamples: List<CycleTrainingSample>,
        globalModels: GlobalModelsBundle? = null
    ): AllModelsTuningResult {
        return AllModelsTuningResult(
            linear = tuneLinearRegression(trainSamples, globalModels),
            forest = tuneRandomForest(trainSamples, globalModels),
            boosting = tuneGradientBoosting(trainSamples, globalModels)
        )
    }

    // ------------------------------------------
    // KALIBRACJA: REGRESJA LINIOWA
    // ------------------------------------------

    fun tuneLinearRegression(
        trainSamples: List<CycleTrainingSample>,
        globalModels: GlobalModelsBundle? = null
    ): ModelTuningResult<LinearHyperparameters> {
        val epochGrid = if (globalModels != null) LINEAR_FINE_TUNE_EPOCHS else LINEAR_EPOCHS
        val defaultParams = if (globalModels != null) {
            LinearHyperparameters(learningRate = 0.01, regularization = 0.001, epochs = 10)
        } else {
            LinearHyperparameters()
        }

        val candidates = buildList {
            for (lr in LINEAR_LEARNING_RATES) {
                for (reg in LINEAR_REGULARIZATIONS) {
                    for (epochs in epochGrid) {
                        add(
                            LinearHyperparameters(
                                learningRate = lr,
                                regularization = reg,
                                epochs = epochs
                            )
                        )
                    }
                }
            }
        }

        return runGridSearch(
            samples = trainSamples,
            candidates = candidates,
            defaultParams = defaultParams,
            fitAndPredict = { foldTrain, testFeatures, params ->
                val model = OnlineLinearRegression(
                    learningRate = params.learningRate,
                    regularization = params.regularization,
                    priorState = globalModels?.linearModel?.toLinearRegressionState()
                )
                model.trainOnSamples(
                    samples = foldTrain,
                    epochs = params.epochs
                )
                model.predict(testFeatures)
            }
        )
    }

    // ------------------------------------------
    // KALIBRACJA: RANDOM FOREST
    // ------------------------------------------

    fun tuneRandomForest(
        trainSamples: List<CycleTrainingSample>,
        globalModels: GlobalModelsBundle? = null
    ): ModelTuningResult<RandomForestHyperparameters> {
        val candidates = buildList {
            for (trees in FOREST_TREES) {
                for (depth in FOREST_DEPTHS) {
                    for (minLeaf in FOREST_MIN_LEAVES) {
                        add(
                            RandomForestHyperparameters(
                                numberOfTrees = trees,
                                maxDepth = depth,
                                minSamplesLeaf = minLeaf
                            )
                        )
                    }
                }
            }
        }

        val globalRfPredictor: ((DoubleArray) -> Double)? = globalModels?.let { bundle ->
            { features -> bundle.randomForestModel.predict(features) }
        }

        return runGridSearch(
            samples = trainSamples,
            candidates = candidates,
            defaultParams = RandomForestHyperparameters(),
            fitAndPredict = { foldTrain, testFeatures, params ->
                val model = RandomForestPredictor(
                    numberOfTrees = params.numberOfTrees,
                    maxDepth = params.maxDepth,
                    minSamplesLeaf = params.minSamplesLeaf,
                    globalPredictor = globalRfPredictor
                )
                model.train(foldTrain)
                model.predict(testFeatures)
            }
        )
    }

    // ------------------------------------------
    // KALIBRACJA: GRADIENT BOOSTING
    // ------------------------------------------

    fun tuneGradientBoosting(
        trainSamples: List<CycleTrainingSample>,
        globalModels: GlobalModelsBundle? = null
    ): ModelTuningResult<GradientBoostingHyperparameters> {
        val candidates = buildList {
            for (trees in BOOSTING_TREES) {
                for (lr in BOOSTING_LEARNING_RATES) {
                    for (depth in BOOSTING_DEPTHS) {
                        add(
                            GradientBoostingHyperparameters(
                                numberOfTrees = trees,
                                learningRate = lr,
                                maxDepth = depth,
                                minSamplesLeaf = BOOSTING_MIN_LEAF
                            )
                        )
                    }
                }
            }
        }

        val globalGbPredictor: ((DoubleArray) -> Double)? = globalModels?.let { bundle ->
            { features -> bundle.gradientBoostingModel.predict(features) }
        }

        return runGridSearch(
            samples = trainSamples,
            candidates = candidates,
            defaultParams = GradientBoostingHyperparameters(),
            fitAndPredict = { foldTrain, testFeatures, params ->
                val model = GradientBoostingPredictor(
                    numberOfTrees = params.numberOfTrees,
                    learningRate = params.learningRate,
                    maxDepth = params.maxDepth,
                    minSamplesLeaf = params.minSamplesLeaf,
                    basePredictor = globalGbPredictor
                )
                model.train(foldTrain)
                model.predict(testFeatures)
            }
        )
    }

    // ------------------------------------------
    // WSPÓLNY SILNIK GRID SEARCH + EXPANDING CV
    // ------------------------------------------

    private fun <P> runGridSearch(
        samples: List<CycleTrainingSample>,
        candidates: List<P>,
        defaultParams: P,
        fitAndPredict: (
            foldTrain: List<CycleTrainingSample>,
            testFeatures: DoubleArray,
            params: P
        ) -> Double
    ): ModelTuningResult<P> {
        // Za mało danych na walidację krzyżową — zwracamy bezpieczne wartości domyślne.
        if (samples.size < MIN_SAMPLES_FOR_CV) {
            return ModelTuningResult(
                bestParams = defaultParams,
                bestCvMae = null,
                testedCombinations = 0,
                cvFolds = 0,
                wasCalibrated = false
            )
        }

        // Wyznaczamy punkty podziału dla walidacji kroczącej (expanding window).
        // Przykład dla 8 próbek: split = 3, 4, 5, 6, 7 (5 kroków CV).
        val firstSplitIndex = maxOf(
            MIN_INITIAL_TRAIN_SIZE,
            samples.size - MAX_CV_FOLDS
        )
        val splitIndices = (firstSplitIndex until samples.size).toList()

        var bestParams = defaultParams
        var bestMae = Double.POSITIVE_INFINITY

        for (candidate in candidates) {
            val cvMae = evaluateCandidateWithExpandingWindow(
                samples = samples,
                splitIndices = splitIndices,
                params = candidate,
                fitAndPredict = fitAndPredict
            )

            if (cvMae < bestMae) {
                bestMae = cvMae
                bestParams = candidate
            }
        }

        return ModelTuningResult(
            bestParams = bestParams,
            bestCvMae = if (bestMae.isFinite()) bestMae else null,
            testedCombinations = candidates.size,
            cvFolds = splitIndices.size,
            wasCalibrated = true
        )
    }

    /**
     * Oblicza średni błąd bezwzględny (MAE) jednego zestawu hiperparametrów
     * w walidacji kroczącej (uczenie na [0..split-1], test na [split]).
     */
    private fun <P> evaluateCandidateWithExpandingWindow(
        samples: List<CycleTrainingSample>,
        splitIndices: List<Int>,
        params: P,
        fitAndPredict: (
            foldTrain: List<CycleTrainingSample>,
            testFeatures: DoubleArray,
            params: P
        ) -> Double
    ): Double {
        var totalAbsoluteError = 0.0

        for (split in splitIndices) {
            val foldTrain = samples.subList(0, split)
            val validationSample = samples[split]

            val prediction = fitAndPredict(
                foldTrain,
                validationSample.features,
                params
            )

            totalAbsoluteError += abs(prediction - validationSample.actualCycleLength)
        }

        return totalAbsoluteError / splitIndices.size
    }
}
