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

        // 2-częściowy podział chronologiczny train / test (80% / 20%) + CV na train (dla 11 próbek: 8 / 3)
        assertTrue(result.hasTestSplit)
        assertEquals(
            result.trainingCycles,
            result.trainSplitCycles + result.testCycles
        )
        assertEquals(8, result.trainSplitCycles)
        assertEquals(3, result.testCycles)
        assertEquals(5, tuning.linear.cvFolds)

        assertEquals(3, result.metrics.size)
        assertEquals(result.testCycles, result.testPoints.size)

        // Najlepszy model musi być wybrany na podstawie CV na zbiorze train (bez podglądania TEST)
        val bestByCv = listOfNotNull(
            tuning.linear.bestCvMae?.let { ModelTrainer.LINEAR to it },
            tuning.forest.bestCvMae?.let { ModelTrainer.FOREST to it },
            tuning.boosting.bestCvMae?.let { ModelTrainer.BOOSTING to it }
        ).minByOrNull { it.second }?.first
        assertEquals(bestByCv, result.bestModelName)
    }
}
