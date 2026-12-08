package com.wat.cycletracker.ml

/**
 * Gradient Boosting Regressor z opcjonalnym modelem bazowym (residual fine-tuning).
 *
 * Implementacja regresji z funkcją straty MSE. Każde kolejne drzewo uczy się
 * przewidywać reszty (błędy) aktualnego modelu.
 *
 * Gdy przekazano [basePredictor] (globalny model z global_models.json), boostowane
 * drzewa uczą się osobistych korekt (residuów) na tle modelu populacyjnego, z tłumieniem
 * Empirical Bayes alpha = n / (n + priorStrength), aby pojedyncze nietypowe cykle nie
 * przeuczyły modelu.
 */
class GradientBoostingPredictor(
    private val numberOfTrees: Int = 50,
    private val learningRate: Double = 0.05,
    private val maxDepth: Int = 2,
    private val minSamplesLeaf: Int = 2,
    private val seed: Int = 42,
    private val basePredictor: ((DoubleArray) -> Double)? = null,
    private val priorStrength: Double = 6.0
) {

    private val trees = mutableListOf<RegressionTree>()

    private var initialPrediction = 28.0

    private var trained = false
    private var trainedSampleCount = 0

    init {
        require(numberOfTrees in 1..500)

        require(
            learningRate.isFinite() &&
                    learningRate > 0.0 &&
                    learningRate <= 1.0
        )

        require(maxDepth in 1..20)
        require(minSamplesLeaf >= 1)
        require(priorStrength >= 0.0 && priorStrength.isFinite())
    }

    // ====================================
    // TRENING / FINE-TUNING GRADIENT BOOSTING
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
        trainedSampleCount = 0

        val features = samples.map {
            it.features.copyOf()
        }.toTypedArray()

        val targets = samples.map {
            it.actualCycleLength
        }.toDoubleArray()

        // Punkt startowy: globalny model bazowy (residual fine-tuning)
        // lub średnia długość cyklu przy treningu od zera.
        val base = basePredictor
        initialPrediction = targets.average()

        val predictions = DoubleArray(targets.size) { index ->
            base?.invoke(features[index]) ?: initialPrediction
        }

        repeat(numberOfTrees) { treeIndex ->

            // Reszty: różnica między rzeczywistą długością a aktualną prognozą.
            val residuals = DoubleArray(targets.size) { index ->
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
                val correction = tree.predict(features[index])
                predictions[index] += learningRate * correction
            }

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

        val base = basePredictor
        if (!trained) {
            if (base != null) {
                return base(features).coerceIn(15.0, 60.0)
            }
            error("Gradient Boosting nie został wytrenowany.")
        }

        var localCorrection = 0.0
        for (tree in trees) {
            localCorrection += learningRate * tree.predict(features)
        }

        val prediction = if (base != null) {
            val alpha = trainedSampleCount / (trainedSampleCount + priorStrength)
            base(features) + alpha * localCorrection
        } else {
            initialPrediction + localCorrection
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
        return trained || basePredictor != null
    }

    fun getTreeCount(): Int {
        return trees.size
    }
}
