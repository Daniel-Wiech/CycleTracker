package com.wat.cycletracker.ml

import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Random Forest Regressor z opcjonalnym modelem globalnym (warm-start / fine-tuning).
 *
 * Przewiduje długość cyklu menstruacyjnego na podstawie 8 cech przygotowanych przez
 * CycleFeatureExtractor. Gdy przekazano [globalPredictor], model działa od razu na
 * bazie wiedzy populacyjnej, a po douczeniu na próbkach użytkowniczki płynnie łączy
 * predykcję globalną i lokalną wagą zależną od liczby lokalnych cykli:
 * alpha = n / (n + priorStrength).
 */
class RandomForestPredictor(
    private val numberOfTrees: Int = 50,
    private val maxDepth: Int = 4,
    private val minSamplesLeaf: Int = 2,
    private val seed: Int = 42,
    private val globalPredictor: ((DoubleArray) -> Double)? = null,
    private val priorStrength: Double = 6.0
) {

    private val trees = mutableListOf<RegressionTree>()

    private var trained = false
    private var trainedSampleCount = 0

    init {
        require(numberOfTrees in 1..500)
        require(maxDepth in 1..20)
        require(minSamplesLeaf >= 1)
        require(priorStrength >= 0.0 && priorStrength.isFinite())
    }

    // ====================================
    // TRENING / FINE-TUNING LASU LOSOWEGO
    // ====================================

    fun train(
        samples: List<CycleTrainingSample>
    ) {
        require(samples.size >= 2) {
            "Random Forest potrzebuje minimum 2 próbek."
        }

        val featureCount =
            CycleFeatureExtractor.FEATURE_COUNT

        require(samples.all {
            it.features.size == featureCount &&
                    it.features.all(Double::isFinite) &&
                    it.actualCycleLength.isFinite()
        })

        trees.clear()
        trained = false
        trainedSampleCount = 0

        val random = Random(seed)

        val featuresPerSplit = sqrt(
            featureCount.toDouble()
        ).toInt().coerceAtLeast(1)

        repeat(numberOfTrees) { treeIndex ->

            // Bootstrap: losujemy próbki ze zwracaniem.
            val bootstrapSamples = List(samples.size) {
                samples[random.nextInt(samples.size)]
            }

            val features = bootstrapSamples
                .map { it.features.copyOf() }
                .toTypedArray()

            val targets = bootstrapSamples
                .map { it.actualCycleLength }
                .toDoubleArray()

            val tree = RegressionTree(
                maxDepth = maxDepth,
                minSamplesLeaf = minSamplesLeaf,
                maxFeatures = featuresPerSplit,
                seed = seed + treeIndex
            )

            tree.fit(features, targets)

            trees.add(tree)
        }

        trainedSampleCount = samples.size
        trained = true
    }

    // ====================================
    // PREDYKCJA
    // ====================================

    fun predict(
        features: DoubleArray
    ): Double {
        require(
            features.size ==
                    CycleFeatureExtractor.FEATURE_COUNT
        )
        require(features.all(Double::isFinite))

        val global = globalPredictor
        if (!trained || trees.isEmpty()) {
            if (global != null) {
                return global(features).coerceIn(15.0, 60.0)
            }
            error("Model Random Forest nie został wytrenowany.")
        }

        val localPrediction = trees.map { tree ->
            tree.predict(features)
        }.average()

        val combined = if (global != null) {
            val globalPrediction = global(features)
            val alpha = trainedSampleCount / (trainedSampleCount + priorStrength)
            (1.0 - alpha) * globalPrediction + alpha * localPrediction
        } else {
            localPrediction
        }

        return combined.coerceIn(15.0, 60.0)
    }

    // ====================================
    // PONOWNY TRENING NA NOWYCH DANYCH
    // ====================================

    fun retrain(
        samples: List<CycleTrainingSample>
    ) {
        train(samples)
    }

    // ====================================
    // INFORMACJE O MODELU
    // ====================================

    fun isTrained(): Boolean {
        return trained || globalPredictor != null
    }

    fun getTreeCount(): Int {
        return trees.size
    }
}
