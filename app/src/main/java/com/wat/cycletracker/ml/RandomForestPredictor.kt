
package com.wat.cycletracker.ml

import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Random Forest Regressor.
 *
 * Przewiduje długość cyklu menstruacyjnego
 * na podstawie 8 cech przygotowanych przez
 * CycleFeatureExtractor.
 */
class RandomForestPredictor(
    private val numberOfTrees: Int = 50,
    private val maxDepth: Int = 4,
    private val minSamplesLeaf: Int = 2,
    private val seed: Int = 42
) {

    private val trees = mutableListOf<RegressionTree>()

    private var trained = false

    init {
        require(numberOfTrees in 1..500)
        require(maxDepth in 1..20)
        require(minSamplesLeaf >= 1)
    }

    // ====================================
    // TRENING LASU LOSOWEGO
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

        trained = true
    }

    // ====================================
    // PREDYKCJA
    // ====================================

    fun predict(
        features: DoubleArray
    ): Double {

        check(trained && trees.isNotEmpty()) {
            "Model Random Forest nie został wytrenowany."
        }

        require(
            features.size ==
                    CycleFeatureExtractor.FEATURE_COUNT
        )

        require(features.all(Double::isFinite))

        val predictions = trees.map { tree ->
            tree.predict(features)
        }

        return predictions
            .average()
            .coerceIn(15.0, 60.0)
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
        return trained
    }

    fun getTreeCount(): Int {
        return trees.size
    }
}
