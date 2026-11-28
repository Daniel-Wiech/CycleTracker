package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate
import java.time.ZoneId

class HyperparameterTunerTest {

    private val tuner = HyperparameterTuner()

    private fun makeSample(dayOffset: Long, prev: List<Int>, actual: Double): CycleTrainingSample {
        return CycleTrainingSample(
            features = doubleArrayOf(
                prev[0] / 30.0,
                prev[1] / 30.0,
                prev[2] / 30.0,
                14.0 / 30.0,
                0.0,
                0.0,
                0.0,
                0.0
            ),
            actualCycleLength = actual,
            cycleStart = LocalDate.of(2025, 1, 1).plusDays(dayOffset),
            predictionDay = 14
        )
    }

    @Test
    fun tuneAllModels_returnsDefaultsWhenTooFewSamples() {
        val samples = listOf(
            makeSample(0, listOf(28, 29, 28), 29.0),
            makeSample(29, listOf(29, 28, 29), 28.0),
            makeSample(57, listOf(28, 29, 28), 29.0),
            makeSample(86, listOf(29, 28, 29), 29.0)
        )

        val result = tuner.tuneAllModels(samples)

        assertFalse(result.linear.wasCalibrated)
        assertFalse(result.forest.wasCalibrated)
        assertFalse(result.boosting.wasCalibrated)
        assertNull(result.linear.bestCvMae)
        assertEquals(LinearHyperparameters(), result.linear.bestParams)
        assertEquals(RandomForestHyperparameters(), result.forest.bestParams)
        assertEquals(GradientBoostingHyperparameters(), result.boosting.bestParams)
    }

    @Test
    fun tuneAllModels_calibratesAllThreeModelsWithExpandingWindowCv() {
        val lengths = listOf(29, 28, 30, 29, 29, 30, 28, 29, 30, 29)
        var dayOffset = 0L
        val samples = (3 until lengths.size).map { i ->
            val sample = makeSample(
                dayOffset = dayOffset,
                prev = listOf(lengths[i - 3], lengths[i - 2], lengths[i - 1]),
                actual = lengths[i].toDouble()
            )
            dayOffset += lengths[i]
            sample
        }

        val result = tuner.tuneAllModels(samples)

        assertTrue(result.linear.wasCalibrated)
        assertTrue(result.forest.wasCalibrated)
        assertTrue(result.boosting.wasCalibrated)

        assertEquals(27, result.linear.testedCombinations)
        assertEquals(18, result.forest.testedCombinations)
        assertEquals(27, result.boosting.testedCombinations)

        assertEquals(4, result.linear.cvFolds)
        assertTrue(result.linear.bestCvMae!! in 0.0..10.0)
        assertTrue(result.forest.bestCvMae!! in 0.0..10.0)
        assertTrue(result.boosting.bestCvMae!! in 0.0..10.0)
    }

    @Test
    fun modelTrainer_runsCalibrationAndValidationEndToEnd() {
        val cycleLengths = listOf(29, 29, 31, 29, 30, 30, 30, 29, 30, 29, 30, 29, 30, 28)
        var current = LocalDate.of(2025, 1, 1)
        val periods = mutableListOf<PeriodEntry>()

        fun toMillis(date: LocalDate): Long =
            date.atStartOfDay(ZoneId.systemDefault()).toInstant().toEpochMilli()

        periods.add(PeriodEntry(startDate = toMillis(current), endDate = toMillis(current.plusDays(4))))
        for (len in cycleLengths) {
            current = current.plusDays(len.toLong())
            periods.add(PeriodEntry(startDate = toMillis(current), endDate = toMillis(current.plusDays(4))))
        }

        val trainer = ModelTrainer()
        val result = trainer.trainAllModels(periods = periods, temperatures = emptyList())

        assertNotNull(result.model)
        assertNotNull(result.randomForest)
        assertNotNull(result.gradientBoosting)
        val tuning = requireNotNull(result.tuningResult)
        assertTrue(tuning.linear.wasCalibrated)
        assertTrue(tuning.forest.wasCalibrated)
        assertTrue(tuning.boosting.wasCalibrated)

        // Pełny 3-częściowy podział train / val / test (dla 11 próbek: 7 / 2 / 2)
        assertTrue(result.hasTestSplit)
        assertEquals(
            result.trainingCycles,
            result.trainSplitCycles + result.validationCycles + result.testCycles
        )
        assertEquals(7, result.trainSplitCycles)
        assertEquals(2, result.validationCycles)
        assertEquals(2, result.testCycles)

        assertEquals(3, result.validationMetrics.size)
        assertEquals(3, result.testMetrics.size)
        assertEquals(result.validationCycles, result.validationPoints.size)
        assertEquals(result.testCycles, result.testPoints.size)

        // Najlepszy model musi być wybrany na podstawie zbioru WALIDACYJNEGO (nie TEST)
        val bestOnValidation = result.validationMetrics.minByOrNull { it.mae }?.modelName
        assertEquals(bestOnValidation, result.bestModelName)
    }
}
