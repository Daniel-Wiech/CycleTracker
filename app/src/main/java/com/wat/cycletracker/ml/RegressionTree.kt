
package com.wat.cycletracker.ml

import kotlin.random.Random

/**
 * Drzewo regresyjne CART.
 *
 * Szuka podziałów minimalizujących sumę
 * kwadratów błędów (SSE).
 *
 * Wspólna implementacja dla:
 * - Random Forest
 * - Gradient Boosting
 */
internal class RegressionTree(
    private val maxDepth: Int = 4,
    private val minSamplesLeaf: Int = 2,
    private val maxFeatures: Int? = null,
    seed: Int = 42
) {

    private val random = Random(seed)

    private data class Node(
        val value: Double,
        val featureIndex: Int = -1,
        val threshold: Double = 0.0,
        val left: Node? = null,
        val right: Node? = null
    )

    private var root: Node? = null
    private var featureCount = 0

    init {
        require(maxDepth >= 1)
        require(minSamplesLeaf >= 1)
        require(maxFeatures == null || maxFeatures >= 1)
    }

    fun fit(
        features: Array<DoubleArray>,
        targets: DoubleArray
    ) {
        require(features.isNotEmpty()) {
            "Brak danych treningowych."
        }

        require(features.size == targets.size) {
            "Niezgodna liczba cech i etykiet."
        }

        featureCount = features.first().size

        require(featureCount > 0)

        require(features.all {
            it.size == featureCount && it.all(Double::isFinite)
        })

        require(targets.all(Double::isFinite))

        root = buildNode(
            features = features,
            targets = targets,
            indices = features.indices.toList(),
            depth = 0
        )
    }

    private fun buildNode(
        features: Array<DoubleArray>,
        targets: DoubleArray,
        indices: List<Int>,
        depth: Int
    ): Node {

        val mean = indices.map {
            targets[it]
        }.average()

        if (
            depth >= maxDepth ||
            indices.size < 2 * minSamplesLeaf
        ) {
            return Node(value = mean)
        }

        val parentSse = indices.sumOf {
            val error = targets[it] - mean
            error * error
        }

        if (parentSse < 1e-12) {
            return Node(value = mean)
        }

        val selectedFeatures =
            (0 until featureCount)
                .shuffled(random)
                .take(
                    maxFeatures
                        ?.coerceAtMost(featureCount)
                        ?: featureCount
                )

        var bestFeature = -1
        var bestThreshold = 0.0
        var bestSse = parentSse

        for (feature in selectedFeatures) {

            val sorted = indices.sortedBy {
                features[it][feature]
            }

            var leftSum = 0.0
            var leftSquaredSum = 0.0

            val totalSum = sorted.sumOf {
                targets[it]
            }

            val totalSquaredSum = sorted.sumOf {
                targets[it] * targets[it]
            }

            for (position in 0 until sorted.lastIndex) {

                val index = sorted[position]
                val target = targets[index]

                leftSum += target
                leftSquaredSum += target * target

                val leftCount = position + 1
                val rightCount = sorted.size - leftCount

                if (
                    leftCount < minSamplesLeaf ||
                    rightCount < minSamplesLeaf
                ) {
                    continue
                }

                val currentValue =
                    features[sorted[position]][feature]

                val nextValue =
                    features[sorted[position + 1]][feature]

                if (currentValue == nextValue) {
                    continue
                }

                val rightSum = totalSum - leftSum
                val rightSquaredSum =
                    totalSquaredSum - leftSquaredSum

                val leftSse = leftSquaredSum -
                        leftSum * leftSum / leftCount

                val rightSse = rightSquaredSum -
                        rightSum * rightSum / rightCount

                val totalSse = leftSse + rightSse

                if (totalSse < bestSse - 1e-10) {

                    bestSse = totalSse
                    bestFeature = feature

                    bestThreshold =
                        currentValue +
                                (nextValue - currentValue) / 2.0
                }
            }
        }

        if (bestFeature == -1) {
            return Node(value = mean)
        }

        val leftIndices = indices.filter {
            features[it][bestFeature] <= bestThreshold
        }

        val rightIndices = indices.filter {
            features[it][bestFeature] > bestThreshold
        }

        if (
            leftIndices.size < minSamplesLeaf ||
            rightIndices.size < minSamplesLeaf
        ) {
            return Node(value = mean)
        }

        return Node(
            value = mean,
            featureIndex = bestFeature,
            threshold = bestThreshold,
            left = buildNode(
                features,
                targets,
                leftIndices,
                depth + 1
            ),
            right = buildNode(
                features,
                targets,
                rightIndices,
                depth + 1
            )
        )
    }

    fun predict(features: DoubleArray): Double {

        require(features.size == featureCount)
        require(features.all(Double::isFinite))

        var node = checkNotNull(root) {
            "Drzewo nie zostało wytrenowane."
        }

        while (node.featureIndex >= 0) {

            node = if (
                features[node.featureIndex] <= node.threshold
            ) {
                checkNotNull(node.left)
            } else {
                checkNotNull(node.right)
            }
        }

        return node.value
    }
}
