package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import java.time.LocalDate
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

// Wyniki oceny pojedynczego modelu na danym podzbiorze (val lub test)
data class CycleModelMetrics(
    val modelName: String,
    val mae: Double,
    val rmse: Double,
    val r2: Double?
)

// Porównanie rzeczywistej i przewidywanej długości dla pojedynczego cyklu (val lub test)
data class ValidationCyclePoint(
    val cycleStart: LocalDate,
    val actualCycleLength: Double,
    val linearPredicted: Double,
    val forestPredicted: Double,
    val boostingPredicted: Double,
    val baselinePredicted: Double
)

// Wyniki całego procesu: kalibracja -> walidacja (wybór modelu) -> train+val -> test końcowy -> model produkcyjny
data class ModelTrainingResult(
    val model: OnlineLinearRegression?,
    val trainingCycles: Int,
    val validationCycles: Int,
    val validationMae: Double?,
    val validationRmse: Double?,
    val baselineMae: Double?,

    val randomForest: RandomForestPredictor? = null,
    val gradientBoosting: GradientBoostingPredictor? = null,

    // Główne metryki raportowane w UI (ze zbioru TEST jeśli dostępny, w przeciwnym razie VAL)
    val metrics: List<CycleModelMetrics> = emptyList(),
    val bestModelName: String? = null,

    // Szczegółowy podział train / val / test
    val trainSplitCycles: Int = 0,
    val testCycles: Int = 0,
    val validationMetrics: List<CycleModelMetrics> = emptyList(),
    val testMetrics: List<CycleModelMetrics> = emptyList(),
    val validationPoints: List<ValidationCyclePoint> = emptyList(),
    val testPoints: List<ValidationCyclePoint> = emptyList(),
    val tuningResult: AllModelsTuningResult? = null
) {
    val hasTestSplit: Boolean
        get() = testCycles > 0
}

class ModelTrainer {

    private val extractor = CycleFeatureExtractor()
    private val tuner = HyperparameterTuner()

    companion object {
        // Od 10 próbek (14 miesiączek) uruchamiamy pełny 3-częściowy podział train / val / test (60 / 20 / 20).
        private const val MIN_TRAIN_VAL_TEST_CYCLES = 10

        // Dla 8-9 próbek (12-13 miesiączek) stosujemy podział 2-częściowy train / val (80 / 20).
        private const val MIN_VALIDATION_ONLY_CYCLES = 8

        const val LINEAR = "Regresja liniowa"
        const val FOREST = "Random Forest"
        const val BOOSTING = "Gradient Boosting"
    }

    // ==========================================
    // GŁÓWNY PIPELINE:
    // 1. Przygotowanie próbek
    // 2. Podział chronologiczny: train / val / test
    // 3. Kalibracja hiperparametrów (tylko train)
    // 4. Wybór najlepszego modelu (train -> val)
    // 5. Ostateczne sprawdzenie (train + val -> test)
    // 6. Modele końcowe (train + val + test = 100%)
    // ==========================================

    fun trainAllModels(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): ModelTrainingResult {

        // --------------------------------------
        // KROK 1: PRZYGOTOWANIE PRÓBEK CYKLI
        // --------------------------------------
        val samples = prepareCycleSamples(periods, temperatures)

        if (samples.size < 2) {
            return ModelTrainingResult(
                model = null,
                trainingCycles = samples.size,
                validationCycles = 0,
                validationMae = null,
                validationRmse = null,
                baselineMae = null
            )
        }

        val validationMetrics = mutableListOf<CycleModelMetrics>()
        val testMetrics = mutableListOf<CycleModelMetrics>()
        val validationPoints = mutableListOf<ValidationCyclePoint>()
        val testPoints = mutableListOf<ValidationCyclePoint>()

        var trainSplitCycles = samples.size
        var validationCycles = 0
        var testCycles = 0
        var baselineMae: Double? = null
        var bestModelName: String? = null
        val tuningResult: AllModelsTuningResult

        when {
            // ==================================
            // WARIANT A: PEŁNY PODZIAŁ TRAIN / VAL / TEST (60% / 20% / 20%)
            // ==================================
            samples.size >= MIN_TRAIN_VAL_TEST_CYCLES -> {
                // KROK 2: Podział chronologiczny bez tasowania
                testCycles = maxOf(2, (samples.size * 0.20).roundToInt())
                validationCycles = maxOf(2, (samples.size * 0.20).roundToInt())
                trainSplitCycles = samples.size - validationCycles - testCycles

                val trainSamples = samples.subList(0, trainSplitCycles)
                val validationSamples = samples.subList(
                    trainSplitCycles,
                    trainSplitCycles + validationCycles
                )
                val testSamples = samples.subList(
                    trainSplitCycles + validationCycles,
                    samples.size
                )

                // KROK 3: Kalibracja hiperparametrów WYŁĄCZNIE na trainSamples
                tuningResult = tuner.tuneAllModels(trainSamples)

                // KROK 4: Trening na trainSamples i wybór najlepszego modelu na validationSamples
                val valLinear = trainLinearModel(trainSamples, tuningResult.linear.bestParams)
                val valForest = trainForestModel(trainSamples, tuningResult.forest.bestParams)
                val valBoosting = trainBoostingModel(trainSamples, tuningResult.boosting.bestParams)

                val valEval = evaluateThreeModels(
                    evaluationSamples = validationSamples,
                    linear = valLinear,
                    forest = valForest,
                    boosting = valBoosting
                )
                validationMetrics.addAll(valEval.metrics)
                validationPoints.addAll(valEval.points)

                // Zwycięzcę wybieramy wyłącznie na zbiorze WALIDACYJNYM (nie podglądamy TEST!).
                bestModelName = validationMetrics.minByOrNull { it.mae }?.modelName

                // KROK 5: Łączenie train + val i OSTATECZNE SPRAWDZENIE na zbiorze TEST
                val trainPlusValSamples = trainSamples + validationSamples

                val testLinear = trainLinearModel(trainPlusValSamples, tuningResult.linear.bestParams)
                val testForest = trainForestModel(trainPlusValSamples, tuningResult.forest.bestParams)
                val testBoosting = trainBoostingModel(trainPlusValSamples, tuningResult.boosting.bestParams)

                val testEval = evaluateThreeModels(
                    evaluationSamples = testSamples,
                    linear = testLinear,
                    forest = testForest,
                    boosting = testBoosting
                )
                testMetrics.addAll(testEval.metrics)
                testPoints.addAll(testEval.points)
                baselineMae = testEval.baselineMae
            }

            // ==================================
            // WARIANT B: PODZIAŁ TRAIN / VAL (80% / 20%) DLA 8-9 PRÓBEK
            // ==================================
            samples.size >= MIN_VALIDATION_ONLY_CYCLES -> {
                validationCycles = ceil(samples.size * 0.20).toInt()
                trainSplitCycles = samples.size - validationCycles

                val trainSamples = samples.take(trainSplitCycles)
                val validationSamples = samples.drop(trainSplitCycles)

                tuningResult = tuner.tuneAllModels(trainSamples)

                val valLinear = trainLinearModel(trainSamples, tuningResult.linear.bestParams)
                val valForest = trainForestModel(trainSamples, tuningResult.forest.bestParams)
                val valBoosting = trainBoostingModel(trainSamples, tuningResult.boosting.bestParams)

                val valEval = evaluateThreeModels(
                    evaluationSamples = validationSamples,
                    linear = valLinear,
                    forest = valForest,
                    boosting = valBoosting
                )
                validationMetrics.addAll(valEval.metrics)
                validationPoints.addAll(valEval.points)
                baselineMae = valEval.baselineMae
                bestModelName = validationMetrics.minByOrNull { it.mae }?.modelName
            }

            // ==================================
            // WARIANT C: ZA MAŁO DANYCH NA HOLDOUT (< 8 PRÓBEK)
            // ==================================
            else -> {
                tuningResult = tuner.tuneAllModels(samples)
            }
        }

        // --------------------------------------
        // KROK 6: MODELE KOŃCOWE NA 100% DANYCH (train + val + test)
        // --------------------------------------
        // Te modele służą do przewidywania kolejnej, przyszłej miesiączki użytkowniczki.
        val finalLinear = trainLinearModel(samples, tuningResult.linear.bestParams)
        val finalForest = trainForestModel(samples, tuningResult.forest.bestParams)
        val finalBoosting = trainBoostingModel(samples, tuningResult.boosting.bestParams)

        // Główne metryki: jeśli był zbiór TEST, raportujemy bezstronne metryki ze zbioru TEST.
        val primaryMetrics = if (testMetrics.isNotEmpty()) testMetrics else validationMetrics
        val linearPrimary = primaryMetrics.firstOrNull { it.modelName == LINEAR }

        return ModelTrainingResult(
            model = finalLinear,
            trainingCycles = samples.size,
            validationCycles = validationCycles,
            validationMae = linearPrimary?.mae,
            validationRmse = linearPrimary?.rmse,
            baselineMae = baselineMae,
            randomForest = finalForest,
            gradientBoosting = finalBoosting,
            metrics = primaryMetrics.sortedBy { it.mae },
            bestModelName = bestModelName,
            trainSplitCycles = trainSplitCycles,
            testCycles = testCycles,
            validationMetrics = validationMetrics.sortedBy { it.mae },
            testMetrics = testMetrics.sortedBy { it.mae },
            validationPoints = validationPoints,
            testPoints = testPoints,
            tuningResult = tuningResult
        )
    }

    // ==========================================
    // METODY POMOCNICZE TRENINGU I EWALUACJI
    // ==========================================

    private data class EvaluationBundle(
        val metrics: List<CycleModelMetrics>,
        val points: List<ValidationCyclePoint>,
        val baselineMae: Double
    )

    private fun evaluateThreeModels(
        evaluationSamples: List<CycleTrainingSample>,
        linear: OnlineLinearRegression,
        forest: RandomForestPredictor,
        boosting: GradientBoostingPredictor
    ): EvaluationBundle {
        val metrics = listOf(
            evaluateModel(LINEAR, evaluationSamples) { linear.predict(it) },
            evaluateModel(FOREST, evaluationSamples) { forest.predict(it) },
            evaluateModel(BOOSTING, evaluationSamples) { boosting.predict(it) }
        )

        val points = mutableListOf<ValidationCyclePoint>()
        val baselineErrors = evaluationSamples.map { sample ->
            val previousAverage =
                ((sample.features[0] + sample.features[1] + sample.features[2]) * 30.0) / 3.0

            points.add(
                ValidationCyclePoint(
                    cycleStart = sample.cycleStart,
                    actualCycleLength = sample.actualCycleLength,
                    linearPredicted = linear.predict(sample.features),
                    forestPredicted = forest.predict(sample.features),
                    boostingPredicted = boosting.predict(sample.features),
                    baselinePredicted = previousAverage
                )
            )

            abs(previousAverage - sample.actualCycleLength)
        }

        return EvaluationBundle(
            metrics = metrics,
            points = points,
            baselineMae = baselineErrors.average()
        )
    }

    private fun prepareCycleSamples(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): List<CycleTrainingSample> {
        val allSamples = extractor.createTrainingSamples(
            periods = periods,
            temperatures = temperatures
        )

        // Jeden przykład z każdego zakończonego cyklu, najlepiej z dnia 14.
        return allSamples
            .filter { it.predictionDay <= 14 }
            .groupBy { it.cycleStart }
            .values
            .mapNotNull { group -> group.maxByOrNull { it.predictionDay } }
            .sortedBy { it.cycleStart }
    }

    private fun trainLinearModel(
        samples: List<CycleTrainingSample>,
        params: LinearHyperparameters
    ): OnlineLinearRegression {
        val model = OnlineLinearRegression(
            learningRate = params.learningRate,
            regularization = params.regularization
        )
        model.trainOnSamples(
            samples = samples,
            epochs = params.epochs
        )
        return model
    }

    private fun trainForestModel(
        samples: List<CycleTrainingSample>,
        params: RandomForestHyperparameters
    ): RandomForestPredictor {
        val model = RandomForestPredictor(
            numberOfTrees = params.numberOfTrees,
            maxDepth = params.maxDepth,
            minSamplesLeaf = params.minSamplesLeaf
        )
        model.train(samples)
        return model
    }

    private fun trainBoostingModel(
        samples: List<CycleTrainingSample>,
        params: GradientBoostingHyperparameters
    ): GradientBoostingPredictor {
        val model = GradientBoostingPredictor(
            numberOfTrees = params.numberOfTrees,
            learningRate = params.learningRate,
            maxDepth = params.maxDepth,
            minSamplesLeaf = params.minSamplesLeaf
        )
        model.train(samples)
        return model
    }

    // ==========================================
    // ZGODNOŚĆ Z POPRZEDNIM API
    // ==========================================

    fun trainLinearRegression(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): ModelTrainingResult {
        return trainAllModels(
            periods = periods,
            temperatures = temperatures
        )
    }

    // ==========================================
    // OCENA DOKŁADNOŚCI POJEDYNCZEGO MODELU
    // ==========================================

    private fun evaluateModel(
        modelName: String,
        samples: List<CycleTrainingSample>,
        predict: (DoubleArray) -> Double
    ): CycleModelMetrics {
        val actual = samples.map { it.actualCycleLength }
        val predicted = samples.map { predict(it.features) }
        val errors = actual.indices.map { index -> predicted[index] - actual[index] }

        val mae = errors.map { abs(it) }.average()
        val rmse = sqrt(errors.map { it.pow(2) }.average())

        val actualMean = actual.average()
        val totalVariance = actual.sumOf { (it - actualMean).pow(2) }
        val sumSquaredErrors = errors.sumOf { it.pow(2) }

        val r2 = if (totalVariance > 0.0) {
            1.0 - sumSquaredErrors / totalVariance
        } else {
            null
        }

        return CycleModelMetrics(
            modelName = modelName,
            mae = mae,
            rmse = rmse,
            r2 = r2
        )
    }

    // ==========================================
    // PREDYKCJE POMOCNICZE
    // ==========================================

    fun predictCurrentCycle(
        model: OnlineLinearRegression,
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>,
        today: LocalDate = LocalDate.now()
    ): Double? {
        val features = extractor.createCurrentFeatures(
            periods = periods,
            temperatures = temperatures,
            today = today
        ) ?: return null

        return model.predict(features)
    }

    fun predictWithBestModel(
        result: ModelTrainingResult,
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>,
        today: LocalDate = LocalDate.now()
    ): Double? {
        val features = extractor.createCurrentFeatures(
            periods = periods,
            temperatures = temperatures,
            today = today
        ) ?: return null

        return when (result.bestModelName) {
            LINEAR -> result.model?.predict(features)
            FOREST -> result.randomForest?.predict(features)
            BOOSTING -> result.gradientBoosting?.predict(features)
            else -> null
        }
    }
}
