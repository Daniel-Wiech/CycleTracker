package com.wat.cycletracker.ml

import com.wat.cycletracker.data.PeriodEntry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.time.LocalDate
import java.time.ZoneId

class GlobalModelsFineTuningTest {

    private fun loadRealAssetBundle(): GlobalModelsBundle {
        val candidates = listOf(
            File("src/main/assets/global_models.json"),
            File("app/src/main/assets/global_models.json")
        )
        val assetFile = candidates.firstOrNull { it.exists() }
            ?: error("Nie znaleziono global_models.json (cwd=${File(".").absolutePath})")
        return GlobalModelsLoader.parseFromJson(assetFile.readText(Charsets.UTF_8))
    }

    private fun buildPeriodsFromLengths(lengths: List<Int>): List<PeriodEntry> {
        var current = LocalDate.of(2025, 1, 1)
        val periods = mutableListOf<PeriodEntry>()

        fun toMillis(date: LocalDate): Long =
            date.atStartOfDay(ZoneId.systemDefault()).toInstant().toEpochMilli()

        periods.add(PeriodEntry(startDate = toMillis(current), endDate = toMillis(current.plusDays(4))))
        for (len in lengths) {
            current = current.plusDays(len.toLong())
            periods.add(PeriodEntry(startDate = toMillis(current), endDate = toMillis(current.plusDays(4))))
        }
        return periods
    }

    @Test
    fun loader_parsesRealGlobalModelsAssetCleanly() {
        val bundle = loadRealAssetBundle()

        assertEquals(2, bundle.schemaVersion)
        assertEquals(1203, bundle.samplesTotal)
        assertEquals(125, bundle.uniqueClientsUsed)
        assertEquals(ModelTrainer.LINEAR, bundle.bestGlobalModelName)
        assertEquals(50, bundle.randomForestModel.trees.size)
        assertEquals(50, bundle.gradientBoostingModel.trees.size)
        assertTrue(bundle.populationPriors.meanCycleLength in 28.0..31.0)
        assertTrue(bundle.populationPriors.meanLutealPhase in 11.0..15.0)

        val features = doubleArrayOf(29.0 / 30.0, 30.0 / 30.0, 29.0 / 30.0, 14.0 / 30.0, 0.0, 0.0, 0.0, 0.0)
        assertTrue(bundle.linearModel.predict(features) in 27.0..32.0)
        assertTrue(bundle.randomForestModel.predict(features) in 27.0..32.0)
        assertTrue(bundle.gradientBoostingModel.predict(features) in 27.0..32.0)

        val bbt = requireNotNull(bundle.bbtDetector)
        val lowTemp = bbt.assess(recentCentered = -0.2, deltaBbt = -0.05, meanLutealPhase = bundle.populationPriors.meanLutealPhase)
        val highTemp = bbt.assess(recentCentered = 0.35, deltaBbt = 0.35, meanLutealPhase = bundle.populationPriors.meanLutealPhase)
        assertTrue(highTemp.postOvulationProbability > lowTemp.postOvulationProbability)
        assertTrue(highTemp.isPostOvulation)
    }

    @Test
    fun modelTrainer_usesPretrainedGlobalModelsOnColdStart() {
        val bundle = loadRealAssetBundle()
        val trainer = ModelTrainer(bundle)

        // 4 początki miesiączek (3 zakończone cykle -> 0 pełnych próbek lokalnych, ale wystarcza do cech bieżącego cyklu)
        val periods = buildPeriodsFromLengths(listOf(28, 29, 28))
        val result = trainer.trainAllModels(periods = periods, temperatures = emptyList())

        assertEquals(ModelAdaptationMode.GLOBAL_PRETRAINED, result.adaptationMode)
        assertEquals(0.0, result.personalizationWeight, 1e-9)
        assertEquals(bundle.bestGlobalModelName, result.bestModelName)
        assertNotNull(result.model)
        assertNotNull(result.randomForest)
        assertNotNull(result.gradientBoosting)

        val features = doubleArrayOf(28.0 / 30.0, 29.0 / 30.0, 28.0 / 30.0, 14.0 / 30.0, 0.0, 0.0, 0.0, 0.0)
        assertEquals(bundle.linearModel.predict(features), result.model!!.predict(features), 1e-6)
        assertEquals(bundle.randomForestModel.predict(features), result.randomForest!!.predict(features), 1e-6)
        assertEquals(bundle.gradientBoostingModel.predict(features), result.gradientBoosting!!.predict(features), 1e-6)
    }

    @Test
    fun modelTrainer_fineTunesGlobalModelsOnUserCycles() {
        val bundle = loadRealAssetBundle()
        val trainer = ModelTrainer(bundle)

        // Użytkowniczka z wyraźnie dłuższymi cyklami (~35 dni) — fine-tuning powinien przesunąć predykcję w górę
        val periods = buildPeriodsFromLengths(
            listOf(35, 34, 36, 35, 35, 34, 36, 35, 35, 36, 34, 35, 35, 36)
        )
        val result = trainer.trainAllModels(periods = periods, temperatures = emptyList())

        assertEquals(ModelAdaptationMode.FINE_TUNED, result.adaptationMode)
        assertTrue(result.hasTestSplit)
        assertEquals(8, result.trainSplitCycles)
        assertEquals(3, result.testCycles)
        assertTrue(result.personalizationWeight > 0.6)
        assertNotNull(result.bestModelName)

        val features = doubleArrayOf(35.0 / 30.0, 35.0 / 30.0, 36.0 / 30.0, 14.0 / 30.0, 0.0, 0.0, 0.0, 0.0)
        val fineTunedLinear = result.model!!.predict(features)
        val fineTunedForest = result.randomForest!!.predict(features)
        val fineTunedBoosting = result.gradientBoosting!!.predict(features)

        assertTrue("Linear fine-tuned=$fineTunedLinear", fineTunedLinear in 33.0..37.5)
        assertTrue("RF fine-tuned=$fineTunedForest", fineTunedForest in 33.0..37.5)
        assertTrue("GB fine-tuned=$fineTunedBoosting", fineTunedBoosting in 33.0..37.5)
    }

    @Test
    fun chainedForecasts_predictsThreeFutureCyclesWithoutMutatingHistory() {
        val bundle = loadRealAssetBundle()
        val latestStart = LocalDate.of(2026, 12, 8)
        val today = LocalDate.of(2026, 12, 21)

        val forecasts = CyclePredictionRepository.buildChainedForecasts(
            latestStart = latestStart,
            initialPreviousLengths = doubleArrayOf(25.0, 28.0, 25.0),
            firstPredictedLength = 27.0,
            periodDurationDays = 6,
            today = today,
            predictNextLength = { features -> bundle.linearModel.predict(features) }
        )

        assertEquals(3, forecasts.size)
        assertEquals(1, forecasts[0].stepIndex)
        assertEquals(2, forecasts[1].stepIndex)
        assertEquals(3, forecasts[2].stepIndex)

        // Krok 1: 08.12 + 27 dni = 04.01.2027 (styczeń)
        assertEquals(LocalDate.of(2027, 1, 4), forecasts[0].predictedStartDate)
        assertEquals(LocalDate.of(2027, 1, 9), forecasts[0].predictedEndDate)

        // Kolejne kroki ściśle rosnące w czasie (np. luty, marzec) i w realnym zakresie długości cyklu
        for (i in 1 until forecasts.size) {
            assertEquals(forecasts[i - 1].predictedStartDate, forecasts[i].cycleStart)
            assertTrue(forecasts[i].predictedStartDate.isAfter(forecasts[i - 1].predictedStartDate))
            assertTrue(forecasts[i].predictedCycleLength in 15.0..60.0)
        }
    }

    @Test
    fun chainedForecasts_stillProducesThreeFutureMonthsWhenFirstIsOverdue() {
        val bundle = loadRealAssetBundle()
        val latestStart = LocalDate.of(2026, 11, 11)
        val today = LocalDate.of(2026, 12, 21)

        val forecasts = CyclePredictionRepository.buildChainedForecasts(
            latestStart = latestStart,
            initialPreviousLengths = doubleArrayOf(25.0, 28.0, 25.0),
            firstPredictedLength = 27.0,
            periodDurationDays = 6,
            today = today,
            predictNextLength = { features -> bundle.linearModel.predict(features) }
        )

        // 1 zaległy (08.12) + 3 przyszłe od today (styczeń, koniec stycznia/luty, marzec)
        assertEquals(4, forecasts.size)
        assertTrue(forecasts[0].predictedStartDate.isBefore(today))
        assertEquals(3, forecasts.count { !it.predictedStartDate.isBefore(today) })
    }
}
