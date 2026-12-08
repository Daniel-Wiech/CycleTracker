
package com.wat.cycletracker.ml

import kotlin.math.abs

data class LinearRegressionState(
    val weights: DoubleArray,
    val bias: Double
)

class OnlineLinearRegression(
    private val featureCount: Int =
        CycleFeatureExtractor.FEATURE_COUNT,
    private val learningRate: Double = 0.01,
    private val regularization: Double = 0.0001,
    private val priorState: LinearRegressionState? = null
) {

    private val weights = DoubleArray(featureCount)

    private var bias = 28.0

    init {
        require(featureCount > 0) {
            "Liczba cech musi być dodatnia."
        }

        require(
            learningRate.isFinite() &&
                    learningRate > 0.0 &&
                    learningRate <= 0.1
        ) {
            "Nieprawidłowy learning rate."
        }

        require(
            regularization.isFinite() &&
                    regularization >= 0.0
        ) {
            "Nieprawidłowa regularyzacja."
        }

        if (priorState != null) {
            restoreState(priorState)
        }
    }

    // =====================================
    // SUROWA PREDYKCJA MODELU
    // =====================================

    private fun predictRaw(
        features: DoubleArray
    ): Double {

        validateFeatures(features)

        var result = bias

        for (i in weights.indices) {
            result += weights[i] * features[i]
        }

        return result
    }

    // =====================================
    // PREDYKCJA DŁUGOŚCI CYKLU
    // =====================================

    fun predict(
        features: DoubleArray
    ): Double {

        val rawPrediction = predictRaw(features)

        return if (rawPrediction.isFinite()) {
            rawPrediction.coerceIn(15.0, 60.0)
        } else {
            28.0
        }
    }

    // =====================================
    // UCZENIE NA NOWYM CYKLU
    // =====================================

    fun train(
        features: DoubleArray,
        actualCycleLength: Double
    ): Double {

        validateFeatures(features)

        require(
            actualCycleLength.isFinite() &&
                    actualCycleLength in 15.0..60.0
        ) {
            "Nieprawidłowa długość cyklu."
        }

        val prediction = predictRaw(features)

        require(prediction.isFinite()) {
            "Nieprawidłowy stan modelu."
        }

        val error = actualCycleLength - prediction

        // Ograniczenie wielkości pojedynczej
        // aktualizacji, aby uniknąć skoków wag.
        val clippedError = error.coerceIn(
            -10.0,
            10.0
        )

        for (i in weights.indices) {

            val gradient =
                clippedError * features[i]

            // Regularyzacja L2-SP: przy fine-tuningu zakotwicza wagi wokół modelu globalnego
            // zamiast ściągać je do zera (zapobiega katastrofalnemu zapominaniu przy małych danych).
            val priorWeight = priorState?.weights?.get(i) ?: 0.0
            val regularizationTerm =
                regularization * (weights[i] - priorWeight)

            weights[i] += learningRate * (
                    gradient - regularizationTerm
                    )
        }

        // Bias aktualizujemy bez regularyzacji
        bias += learningRate * clippedError

        return abs(error)
    }

    // =====================================
    // TRENING NA WIELU CYKLACH
    // =====================================

    fun trainOnSamples(
        samples: List<CycleTrainingSample>,
        epochs: Int = 1
    ): Double? {

        require(epochs in 1..100) {
            "Liczba epok musi być od 1 do 100."
        }

        if (samples.isEmpty()) {
            return null
        }

        var totalError = 0.0
        var count = 0

        repeat(epochs) {

            for (sample in samples) {

                val error = train(
                    features = sample.features,
                    actualCycleLength =
                        sample.actualCycleLength
                )

                totalError += error
                count++
            }
        }

        return totalError / count
    }

    // =====================================
    // POBIERANIE STANU MODELU
    // =====================================

    fun getState(): LinearRegressionState {

        return LinearRegressionState(
            weights = weights.copyOf(),
            bias = bias
        )
    }

    // =====================================
    // PRZYWRACANIE STANU MODELU
    // =====================================

    fun restoreState(
        state: LinearRegressionState
    ) {

        require(state.weights.size == featureCount) {
            "Nieprawidłowa liczba wag."
        }

        require(
            state.weights.all { it.isFinite() } &&
                    state.bias.isFinite()
        ) {
            "Stan modelu zawiera nieprawidłowe dane."
        }

        for (i in weights.indices) {
            weights[i] = state.weights[i]
        }

        bias = state.bias
    }

    // =====================================
    // RESET MODELU
    // =====================================

    fun reset() {

        if (priorState != null) {
            restoreState(priorState)
        } else {
            weights.fill(0.0)
            bias = 28.0
        }
    }

    // =====================================
    // WALIDACJA DANYCH WEJŚCIOWYCH
    // =====================================

    private fun validateFeatures(
        features: DoubleArray
    ) {

        require(features.size == featureCount) {
            "Oczekiwano $featureCount cech, " +
                    "otrzymano ${features.size}."
        }

        require(features.all { it.isFinite() }) {
            "Cechy muszą być skończonymi liczbami."
        }
    }
}
