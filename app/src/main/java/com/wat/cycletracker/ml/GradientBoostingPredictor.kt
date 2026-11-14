
package com.wat.cycletracker.ml

/**
 * Gradient Boosting Regressor.
 *
 * Implementacja regresji z funkcją straty MSE.
 * Każde kolejne drzewo uczy się przewidywać
 * reszty (błędy) aktualnego modelu.
 *
 * Nie jest to pełna implementacja XGBoost.
 */
class GradientBoostingPredictor(
    private val numberOfTrees: Int = 50,
    private val learningRate: Double = 0.05,
    private val maxDepth: Int = 2,
    private val minSamplesLeaf: Int = 2,
    private val seed: Int = 42
) {

    private val trees = mutableListOf<RegressionTree>()

    private var initialPrediction = 28.0

    private var trained = false

    init {
        require(numberOfTrees in 1..500)

        require(
            learningRate.isFinite() &&
                    learningRate > 0.0 &&
                    learningRate <= 1.0
        )

        require(maxDepth in 1..20)
        require(minSamplesLeaf >= 1)
    }

    // ====================================
    // TRENING GRADIENT BOOSTING
    // ====================================

    fun train(
        samples: List<CycleTrainingSample>
    ) {

        require(samples.size >= 2) {
            "Gradient Boosting potrzebuje minimum 2 próbek."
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

        val features = samples.map {
            it.features.copyOf()
        }.toTypedArray()

        val targets = samples.map {
            it.actualCycleLength
        }.toDoubleArray()

        // Model początkowy: średnia długość
        // cyklu w danych treningowych.
        initialPrediction = targets.average()

        val predictions = DoubleArray(
            targets.size
        ) {
            initialPrediction
        }

        repeat(numberOfTrees) { treeIndex ->

            // Reszty: różnica między rzeczywistą
            // długością a aktualną prognozą.
            val residuals = DoubleArray(targets.size) {
                    index ->
                targets[index] - predictions[index]
            }

            // Każde drzewo uczy się nowych reszt.
            val tree = RegressionTree(
                maxDepth = maxDepth,
                minSamplesLeaf = minSamplesLeaf,
                maxFeatures = null,
                seed = seed + treeIndex
            )

            tree.fit(
                features = features,
                targets = residuals
            )

            // Aktualizacja prognoz treningowych.
            for (index in predictions.indices) {

                val correction = tree.predict(
                    features[index]
                )

                predictions[index] +=
                    learningRate * correction
            }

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

        check(trained) {
            "Gradient Boosting nie został wytrenowany."
        }

        require(
            features.size ==
                    CycleFeatureExtractor.FEATURE_COUNT
        )

        require(features.all(Double::isFinite))

        var prediction = initialPrediction

        for (tree in trees) {

            val correction = tree.predict(features)

            prediction += learningRate * correction
        }

        return prediction.coerceIn(15.0, 60.0)
    }

    // ====================================
    // PONOWNY TRENING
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
