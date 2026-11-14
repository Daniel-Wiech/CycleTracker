
package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import java.time.LocalDate
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.pow
import kotlin.math.sqrt

// Wyniki oceny pojedynczego modelu
data class CycleModelMetrics(
    val modelName: String,
    val mae: Double,
    val rmse: Double,
    val r2: Double?
)

// Wyniki całego procesu treningowego
data class ModelTrainingResult(
    val model: OnlineLinearRegression?,
    val trainingCycles: Int,
    val validationCycles: Int,
    val validationMae: Double?,
    val validationRmse: Double?,
    val baselineMae: Double?,

    val randomForest: RandomForestPredictor? = null,
    val gradientBoosting: GradientBoostingPredictor? = null,

    val metrics: List<CycleModelMetrics> = emptyList(),
    val bestModelName: String? = null
)

class ModelTrainer {

    private val extractor = CycleFeatureExtractor()

    companion object {
        private const val EPOCHS = 20
        private const val MIN_VALIDATION_CYCLES = 8

        const val LINEAR = "Regresja liniowa"
        const val FOREST = "Random Forest"
        const val BOOSTING = "Gradient Boosting"
    }

    // ==========================================
    // GŁÓWNY TRENING TRZECH MODELI
    // ==========================================

    fun trainAllModels(
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): ModelTrainingResult {

        val allSamples = extractor.createTrainingSamples(
            periods = periods,
            temperatures = temperatures
        )

        // Jeden przykład z każdego zakończonego
        // cyklu, najlepiej z dnia 14.
        val samples = allSamples
            .filter { it.predictionDay <= 14 }
            .groupBy { it.cycleStart }
            .values
            .mapNotNull { group ->
                group.maxByOrNull { it.predictionDay }
            }
            .sortedBy { it.cycleStart }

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

        val metrics = mutableListOf<CycleModelMetrics>()

        var validationCycles = 0
        var baselineMae: Double? = null

        // ======================================
        // PODZIAŁ CHRONOLOGICZNY
        // ======================================

        if (samples.size >= MIN_VALIDATION_CYCLES) {

            validationCycles = ceil(
                samples.size * 0.20
            ).toInt()

            val splitIndex =
                samples.size - validationCycles

            val trainSamples = samples.take(splitIndex)

            val validationSamples = samples.drop(splitIndex)

            // ==================================
            // MODEL 1: REGRESJA LINIOWA
            // ==================================

            val linear = OnlineLinearRegression()

            linear.trainOnSamples(
                samples = trainSamples,
                epochs = EPOCHS
            )

            metrics.add(
                evaluateModel(
                    modelName = LINEAR,
                    samples = validationSamples,
                    predict = { features ->
                        linear.predict(features)
                    }
                )
            )

            // ==================================
            // MODEL 2: RANDOM FOREST
            // ==================================

            val forest = RandomForestPredictor(
                numberOfTrees = 50,
                maxDepth = 4,
                minSamplesLeaf = 2
            )

            forest.train(trainSamples)

            metrics.add(
                evaluateModel(
                    modelName = FOREST,
                    samples = validationSamples,
                    predict = { features ->
                        forest.predict(features)
                    }
                )
            )

            // ==================================
            // MODEL 3: GRADIENT BOOSTING
            // ==================================

            val boosting = GradientBoostingPredictor(
                numberOfTrees = 50,
                learningRate = 0.05,
                maxDepth = 2,
                minSamplesLeaf = 2
            )

            boosting.train(trainSamples)

            metrics.add(
                evaluateModel(
                    modelName = BOOSTING,
                    samples = validationSamples,
                    predict = { features ->
                        boosting.predict(features)
                    }
                )
            )

            // ==================================
            // MODEL REFERENCYJNY
            // ==================================

            val baselineErrors = validationSamples.map { sample ->

                // Pierwsze trzy cechy przechowują
                // długości poprzednich cykli / 30.
                val previousAverage = (
                        sample.features[0] +
                                sample.features[1] +
                                sample.features[2]
                        ) * 30.0 / 3.0

                abs(
                    previousAverage -
                            sample.actualCycleLength
                )
            }

            baselineMae = baselineErrors.average()
        }

        // ======================================
        // MODELE KOŃCOWE
        // ======================================
        // Po walidacji uczymy osobne modele na
        // wszystkich dostępnych cyklach.
        // Nie wykorzystujemy ich do obliczania
        // powyższych metryk walidacyjnych.

        val finalLinear = OnlineLinearRegression()

        finalLinear.trainOnSamples(
            samples = samples,
            epochs = EPOCHS
        )

        val finalForest = RandomForestPredictor(
            numberOfTrees = 50,
            maxDepth = 4,
            minSamplesLeaf = 2
        )

        finalForest.train(samples)

        val finalBoosting = GradientBoostingPredictor(
            numberOfTrees = 50,
            learningRate = 0.05,
            maxDepth = 2,
            minSamplesLeaf = 2
        )

        finalBoosting.train(samples)

        val bestModel = metrics.minByOrNull {
            it.mae
        }

        val linearMetrics = metrics.firstOrNull {
            it.modelName == LINEAR
        }

        return ModelTrainingResult(
            model = finalLinear,
            trainingCycles = samples.size,
            validationCycles = validationCycles,
            validationMae = linearMetrics?.mae,
            validationRmse = linearMetrics?.rmse,
            baselineMae = baselineMae,
            randomForest = finalForest,
            gradientBoosting = finalBoosting,
            metrics = metrics.sortedBy { it.mae },
            bestModelName = bestModel?.modelName
        )
    }

    // ==========================================
    // ZGODNOŚĆ Z POPRZEDNIM REPOZYTORIUM
    // ==========================================
    // Dzięki temu nie musimy teraz zmieniać
    // CyclePredictionRepository.kt.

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
    // OCENA DOKŁADNOŚCI MODELU
    // ==========================================

    private fun evaluateModel(
        modelName: String,
        samples: List<CycleTrainingSample>,
        predict: (DoubleArray) -> Double
    ): CycleModelMetrics {

        val actual = samples.map {
            it.actualCycleLength
        }

        val predicted = samples.map {
            predict(it.features)
        }

        val errors = actual.indices.map { index ->
            predicted[index] - actual[index]
        }

        val mae = errors
            .map { abs(it) }
            .average()

        val rmse = sqrt(
            errors.map { it.pow(2) }.average()
        )

        val actualMean = actual.average()

        val totalVariance = actual.sumOf {
            (it - actualMean).pow(2)
        }

        val sumSquaredErrors = errors.sumOf {
            it.pow(2)
        }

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
    // PREDYKCJA REGRESJI LINIOWEJ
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

    // ==========================================
    // PREDYKCJA WYBRANEGO MODELU
    // ==========================================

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

            LINEAR ->
                result.model?.predict(features)

            FOREST ->
                result.randomForest?.predict(features)

            BOOSTING ->
                result.gradientBoosting?.predict(features)

            else -> null
        }
    }
}
