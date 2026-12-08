package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import java.time.LocalDate
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.pow
import kotlin.math.sqrt

// Wyniki oceny pojedynczego modelu na niezależnym zbiorze testowym
data class CycleModelMetrics(
    val modelName: String,
    val mae: Double,
    val rmse: Double,
    val r2: Double?
)

// Porównanie rzeczywistej i przewidywanej długości dla pojedynczego cyklu testowego
data class ValidationCyclePoint(
    val cycleStart: LocalDate,
    val actualCycleLength: Double,
    val linearPredicted: Double,
    val forestPredicted: Double,
    val boostingPredicted: Double,
    val baselinePredicted: Double
)

// Wyniki całego procesu: załadowanie modelu globalnego -> fine-tuning (train/test 80/20 + CV) -> model produkcyjny (100%)
data class ModelTrainingResult(
    val model: OnlineLinearRegression?,
    val trainingCycles: Int,
    val validationMae: Double?,
    val validationRmse: Double?,
    val baselineMae: Double?,

    val randomForest: RandomForestPredictor? = null,
    val gradientBoosting: GradientBoostingPredictor? = null,

    // Metryki ze zbioru testowego (20% chronologiczny holdout)
    val metrics: List<CycleModelMetrics> = emptyList(),
    // Najlepszy model wybrany wyłącznie na podstawie CV na zbiorze treningowym (lub globalny przy zimnym starcie)
    val bestModelName: String? = null,

    // Podział train / test (80% / 20%)
    val trainSplitCycles: Int = 0,
    val testCycles: Int = 0,
    val testPoints: List<ValidationCyclePoint> = emptyList(),
    val tuningResult: AllModelsTuningResult? = null,

    // Informacja o trybie transfer learningu / fine-tuningu
    val adaptationMode: ModelAdaptationMode = ModelAdaptationMode.LOCAL_ONLY,
    val personalizationWeight: Double = 0.0
) {
    val hasTestSplit: Boolean
        get() = testCycles > 0
}

class ModelTrainer(
    private val globalModels: GlobalModelsBundle? = null
) {

    private val extractor = CycleFeatureExtractor()
    private val tuner = HyperparameterTuner()

    companion object {
        // Od 8 próbek (12 miesiączek) uruchamiamy chronologiczny podział train / test (80% / 20%)
        // wraz z walidacją kroczącą (expanding-window CV) na zbiorze train.
        private const val MIN_TEST_SPLIT_CYCLES = 8

        // Siła modelu globalnego w adaptacji Empirical Bayes: alpha = n / (n + PRIOR_STRENGTH).
        const val PRIOR_STRENGTH = 6.0

        const val LINEAR = "Regresja liniowa"
        const val FOREST = "Random Forest"
        const val BOOSTING = "Gradient Boosting"
    }

    // ==========================================
    // GŁÓWNY PIPELINE (GLOBALNY START + FINE-TUNING):
    // 1. Przygotowanie próbek cykli
    // 2. Jeśli < 2 próbki: zwracamy gotowe modele globalne (bez lokalnego fine-tuningu)
    // 3. Jeśli >= 8 próbek: podział chronologiczny train (80%) / test (20%)
    //    -> kalibracja fine-tuningu i wybór modelu przez CV (tylko na train)
    //    -> ocena bezstronna na nietkniętym zbiorze test (20%)
    // 4. Modele produkcyjne: załadowanie globalnych + fine-tuning na 100% danych użytkowniczki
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
            val bundle = globalModels
            if (bundle != null) {
                // Zimny start z załadowanym modelem globalnym (brak jeszcze >= 2 lokalnych próbek do fine-tuningu)
                return ModelTrainingResult(
                    model = OnlineLinearRegression(
                        priorState = bundle.linearModel.toLinearRegressionState()
                    ),
                    trainingCycles = samples.size,
                    validationMae = null,
                    validationRmse = null,
                    baselineMae = null,
                    randomForest = RandomForestPredictor(
                        globalPredictor = { bundle.randomForestModel.predict(it) },
                        priorStrength = PRIOR_STRENGTH
                    ),
                    gradientBoosting = GradientBoostingPredictor(
                        basePredictor = { bundle.gradientBoostingModel.predict(it) },
                        priorStrength = PRIOR_STRENGTH
                    ),
                    bestModelName = bundle.bestGlobalModelName,
                    adaptationMode = ModelAdaptationMode.GLOBAL_PRETRAINED,
                    personalizationWeight = 0.0
                )
            }

            return ModelTrainingResult(
                model = null,
                trainingCycles = samples.size,
                validationMae = null,
                validationRmse = null,
                baselineMae = null,
                adaptationMode = ModelAdaptationMode.LOCAL_ONLY,
                personalizationWeight = 0.0
            )
        }

        val testMetrics = mutableListOf<CycleModelMetrics>()
        val testPoints = mutableListOf<ValidationCyclePoint>()

        var trainSplitCycles = samples.size
        var testCycles = 0
        var baselineMae: Double? = null
        var bestModelName: String?
        val tuningResult: AllModelsTuningResult

        if (samples.size >= MIN_TEST_SPLIT_CYCLES) {
            // --------------------------------------
            // KROK 2: PODZIAŁ CHRONOLOGICZNY TRAIN (80%) / TEST (20%)
            // --------------------------------------
            testCycles = ceil(samples.size * 0.20).toInt()
            trainSplitCycles = samples.size - testCycles

            val trainSamples = samples.take(trainSplitCycles)
            val testSamples = samples.drop(trainSplitCycles)

            // --------------------------------------
            // KROK 3: KALIBRACJA FINE-TUNINGU I WYBÓR MODELU PRZEZ CV (TYLKO NA TRAIN)
            // --------------------------------------
            tuningResult = tuner.tuneAllModels(trainSamples, globalModels)

            // Wybieramy zwycięski model na podstawie błędu CV (bez podglądania zbioru TEST!).
            bestModelName = selectBestModelFromCv(tuningResult)

            // --------------------------------------
            // KROK 4: FINE-TUNING NA TRAIN I OCENA NA NIETKNIĘTYM ZBIORZE TEST
            // --------------------------------------
            val testLinear = trainLinearModel(trainSamples, tuningResult.linear.bestParams)
            val testForest = trainForestModel(trainSamples, tuningResult.forest.bestParams)
            val testBoosting = trainBoostingModel(trainSamples, tuningResult.boosting.bestParams)

            val testEval = evaluateThreeModels(
                evaluationSamples = testSamples,
                linear = testLinear,
                forest = testForest,
                boosting = testBoosting
            )
            testMetrics.addAll(testEval.metrics)
            testPoints.addAll(testEval.points)
            baselineMae = testEval.baselineMae

            if (bestModelName == null) {
                bestModelName = globalModels?.bestGlobalModelName
                    ?: testMetrics.minByOrNull { it.mae }?.modelName
            }
        } else {
            // Za mało danych na podział holdout (< 8 próbek) — kalibrujemy jeśli >= 5 próbek.
            tuningResult = tuner.tuneAllModels(samples, globalModels)
            bestModelName = selectBestModelFromCv(tuningResult)
                ?: globalModels?.bestGlobalModelName
        }

        // --------------------------------------
        // KROK 5: MODELE PRODUKCYJNE (GLOBALNY START + FINE-TUNING NA 100% DANYCH)
        // --------------------------------------
        val finalLinear = trainLinearModel(samples, tuningResult.linear.bestParams)
        val finalForest = trainForestModel(samples, tuningResult.forest.bestParams)
        val finalBoosting = trainBoostingModel(samples, tuningResult.boosting.bestParams)

        val linearTestMetrics = testMetrics.firstOrNull { it.modelName == LINEAR }
        val adaptationMode = if (globalModels != null) {
            ModelAdaptationMode.FINE_TUNED
        } else {
            ModelAdaptationMode.LOCAL_ONLY
        }
        val personalizationWeight = if (globalModels != null) {
            samples.size / (samples.size + PRIOR_STRENGTH)
        } else {
            1.0
        }

        return ModelTrainingResult(
            model = finalLinear,
            trainingCycles = samples.size,
            validationMae = linearTestMetrics?.mae,
            validationRmse = linearTestMetrics?.rmse,
            baselineMae = baselineMae,
            randomForest = finalForest,
            gradientBoosting = finalBoosting,
            metrics = testMetrics.sortedBy { it.mae },
            bestModelName = bestModelName,
            trainSplitCycles = trainSplitCycles,
            testCycles = testCycles,
            testPoints = testPoints,
            tuningResult = tuningResult,
            adaptationMode = adaptationMode,
            personalizationWeight = personalizationWeight
        )
    }

    // ==========================================
    // WYBÓR NAJLEPSZEGO MODELU NA PODSTAWIE CV
    // ==========================================

    private fun selectBestModelFromCv(tuning: AllModelsTuningResult): String? {
        val cvScores = listOfNotNull(
            tuning.linear.bestCvMae?.let { LINEAR to it },
            tuning.forest.bestCvMae?.let { FOREST to it },
            tuning.boosting.bestCvMae?.let { BOOSTING to it }
        )
        return cvScores.minByOrNull { it.second }?.first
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
            regularization = params.regularization,
            priorState = globalModels?.linearModel?.toLinearRegressionState()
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
        val globalRfPredictor: ((DoubleArray) -> Double)? = globalModels?.let { bundle ->
            { features -> bundle.randomForestModel.predict(features) }
        }
        val model = RandomForestPredictor(
            numberOfTrees = params.numberOfTrees,
            maxDepth = params.maxDepth,
            minSamplesLeaf = params.minSamplesLeaf,
            globalPredictor = globalRfPredictor,
            priorStrength = PRIOR_STRENGTH
        )
        model.train(samples)
        return model
    }

    private fun trainBoostingModel(
        samples: List<CycleTrainingSample>,
        params: GradientBoostingHyperparameters
    ): GradientBoostingPredictor {
        val globalGbPredictor: ((DoubleArray) -> Double)? = globalModels?.let { bundle ->
            { features -> bundle.gradientBoostingModel.predict(features) }
        }
        val model = GradientBoostingPredictor(
            numberOfTrees = params.numberOfTrees,
            learningRate = params.learningRate,
            maxDepth = params.maxDepth,
            minSamplesLeaf = params.minSamplesLeaf,
            basePredictor = globalGbPredictor,
            priorStrength = PRIOR_STRENGTH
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
            1.0 - (sumSquaredErrors / totalVariance)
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
