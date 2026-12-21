package com.wat.cycletracker.ml

import android.content.Context
import com.wat.cycletracker.data.DatabaseProvider
import com.wat.cycletracker.data.PeriodEntry
import com.wat.cycletracker.data.TemperatureEntry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.temporal.ChronoUnit
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.roundToLong
import kotlin.math.sqrt

data class ModelPrediction(
    val modelName: String,
    val predictedCycleLength: Double,
    val predictedPeriodDate: LocalDate,
    val mae: Double?,
    val rmse: Double?,
    val r2: Double?,
    val hyperparametersSummary: String = "",
    val tuningCvMae: Double? = null,
    val testedCombinations: Int = 0,
    val cvFolds: Int = 0,
    val wasCalibrated: Boolean = false
)

data class HistoricalCyclePoint(
    val cycleStart: LocalDate,
    val cycleLengthDays: Int,
    val periodDurationDays: Int?
)

data class DailyBbtPoint(
    val date: LocalDate,
    val cycleDay: Int?,
    val temperatureCelsius: Double
)

data class CycleStatistics(
    val completedCycles: Int = 0,
    val averageCycleLength: Double? = null,
    val medianCycleLength: Double? = null,
    val stdDevCycleLength: Double? = null,
    val minCycleLength: Int? = null,
    val maxCycleLength: Int? = null,
    val averagePeriodDuration: Double? = null,
    val totalTemperatureCount: Int = 0
)

data class CurrentFeaturesSummary(
    val currentCycleDay: Int,
    val previousThreeLengths: List<Int>,
    val baselineTemperature: Double?,
    val recentTemperature: Double?,
    val temperatureDelta: Double?
)

data class FutureCycleForecast(
    val stepIndex: Int,
    val cycleStart: LocalDate,
    val predictedStartDate: LocalDate,
    val predictedEndDate: LocalDate,
    val predictedCycleLength: Double
)

data class CyclePredictionResult(
    val predictedCycleLength: Double?,
    val predictedPeriodDate: LocalDate?,
    val latestPeriodStart: LocalDate?,
    val trainingCycles: Int,
    val validationMae: Double?,
    val baselineMae: Double?,
    val message: String,
    val modelPredictions: List<ModelPrediction> = emptyList(),
    val bestModelName: String? = null,
    val trainSplitCycles: Int = 0,
    val testCycles: Int = 0,
    val hasTestSplit: Boolean = false,
    val historicalCycles: List<HistoricalCyclePoint> = emptyList(),
    val validationPoints: List<ValidationCyclePoint> = emptyList(),
    val cycleStatistics: CycleStatistics = CycleStatistics(),
    val currentFeatures: CurrentFeaturesSummary? = null,
    val bbtSeries: List<DailyBbtPoint> = emptyList(),
    val bbtFromCurrentCycle: Boolean = false,
    val adaptationMode: ModelAdaptationMode = ModelAdaptationMode.LOCAL_ONLY,
    val personalizationWeight: Double = 0.0,
    val globalDatasetSamples: Int = 0,
    val bbtOvulationAssessment: BbtOvulationAssessment? = null,
    val futureForecasts: List<FutureCycleForecast> = emptyList()
)

class CyclePredictionRepository(context: Context) {
    private val appContext = context.applicationContext
    private val database = DatabaseProvider.getDatabase(appContext)
    private val periodDao = database.periodDao()
    private val temperatureDao = database.temperatureDao()
    private val globalModels: GlobalModelsBundle? by lazy {
        GlobalModelsLoader.loadFromAssets(appContext)
    }
    private val trainer: ModelTrainer by lazy { ModelTrainer(globalModels) }
    private val extractor = CycleFeatureExtractor()

    private fun Long.toLocalDate(): LocalDate =
        Instant.ofEpochMilli(this)
            .atZone(ZoneId.systemDefault())
            .toLocalDate()

    suspend fun getPrediction(today: LocalDate = LocalDate.now()): CyclePredictionResult =
        withContext(Dispatchers.Default) {
            try {
                val periods = periodDao.getAll()
                val temperatures = temperatureDao.getAll()
                val bundle = globalModels

                val latestStart = periods
                    .map { it.startDate.toLocalDate() }
                    .filter { !it.isAfter(today) }
                    .maxOrNull()

                val historicalCycles = buildHistoricalCycles(periods)
                val statistics = buildCycleStatistics(historicalCycles, periods, temperatures)
                val (bbtSeries, bbtFromCurrentCycle) = buildBbtSeries(
                    temperatures = temperatures,
                    latestStart = latestStart,
                    today = today
                )

                if (latestStart == null) {
                    return@withContext emptyResult(
                        message = "Brak zapisanych miesiączek.",
                        historicalCycles = historicalCycles,
                        cycleStatistics = statistics,
                        bbtSeries = bbtSeries,
                        bbtFromCurrentCycle = bbtFromCurrentCycle,
                        globalDatasetSamples = bundle?.samplesTotal ?: 0
                    )
                }

                val features = extractor.createCurrentFeatures(
                    periods = periods,
                    temperatures = temperatures,
                    today = today
                )

                // Zimny start (1–3 miesiączki): mamy za mało cykli na wektor 3 poprzednich długości,
                // ale z global_models.json możemy od razu podać prognozę z rozkładu populacyjnego.
                if (features == null) {
                    if (bundle != null) {
                        return@withContext buildPopulationPriorResult(
                            bundle = bundle,
                            latestStart = latestStart,
                            today = today,
                            historicalCycles = historicalCycles,
                            statistics = statistics,
                            temperatures = temperatures,
                            bbtSeries = bbtSeries,
                            bbtFromCurrentCycle = bbtFromCurrentCycle
                        )
                    }

                    return@withContext emptyResult(
                        message = "Za mało danych do treningu ML. Potrzeba przynajmniej czterech początków miesiączek.",
                        latestStart = latestStart,
                        historicalCycles = historicalCycles,
                        cycleStatistics = statistics,
                        bbtSeries = bbtSeries,
                        bbtFromCurrentCycle = bbtFromCurrentCycle
                    )
                }

                val trained = trainer.trainAllModels(periods, temperatures)
                val linear = trained.model
                val forest = trained.randomForest
                val boosting = trained.gradientBoosting

                if (linear == null || forest == null || boosting == null) {
                    return@withContext emptyResult(
                        message = "Za mało danych do treningu ML. Potrzeba przynajmniej sześciu początków miesiączek.",
                        latestStart = latestStart,
                        trainingCycles = trained.trainingCycles,
                        historicalCycles = historicalCycles,
                        cycleStatistics = statistics,
                        bbtSeries = bbtSeries,
                        bbtFromCurrentCycle = bbtFromCurrentCycle,
                        globalDatasetSamples = bundle?.samplesTotal ?: 0
                    )
                }

                val currentFeaturesSummary = buildCurrentFeaturesSummary(
                    features = features,
                    latestStart = latestStart,
                    temperatures = temperatures,
                    today = today
                )

                val bbtAssessment = computeBbtOvulationAssessment(
                    bundle = bundle,
                    recentTemperature = currentFeaturesSummary.recentTemperature,
                    temperatureDelta = currentFeaturesSummary.temperatureDelta
                )

                val metricsByName = trained.metrics.associateBy { it.modelName }
                val tuning = trained.tuningResult
                val outputs = listOf(
                    ModelTrainer.LINEAR to linear.predict(features),
                    ModelTrainer.FOREST to forest.predict(features),
                    ModelTrainer.BOOSTING to boosting.predict(features)
                ).map { (name, length) ->
                    val metrics = metricsByName[name]
                    val (paramsSummary, cvMae, testedCount, folds, calibrated) = when (name) {
                        ModelTrainer.LINEAR -> tuning?.linear?.let {
                            TuningMeta(
                                summary = it.bestParams.toReadableSummary(),
                                cvMae = it.bestCvMae,
                                tested = it.testedCombinations,
                                folds = it.cvFolds,
                                calibrated = it.wasCalibrated
                            )
                        }
                        ModelTrainer.FOREST -> tuning?.forest?.let {
                            TuningMeta(
                                summary = it.bestParams.toReadableSummary(),
                                cvMae = it.bestCvMae,
                                tested = it.testedCombinations,
                                folds = it.cvFolds,
                                calibrated = it.wasCalibrated
                            )
                        }
                        ModelTrainer.BOOSTING -> tuning?.boosting?.let {
                            TuningMeta(
                                summary = it.bestParams.toReadableSummary(),
                                cvMae = it.bestCvMae,
                                tested = it.testedCombinations,
                                folds = it.cvFolds,
                                calibrated = it.wasCalibrated
                            )
                        }
                        else -> null
                    } ?: TuningMeta()

                    ModelPrediction(
                        modelName = name,
                        predictedCycleLength = length,
                        predictedPeriodDate = latestStart.plusDays(length.roundToLong()),
                        mae = metrics?.mae,
                        rmse = metrics?.rmse,
                        r2 = metrics?.r2,
                        hyperparametersSummary = paramsSummary,
                        tuningCvMae = cvMae,
                        testedCombinations = testedCount,
                        cvFolds = folds,
                        wasCalibrated = calibrated
                    )
                }

                val chosen = outputs.firstOrNull {
                    it.modelName == trained.bestModelName
                } ?: outputs.first()

                val periodDurationDays = resolvePeriodDurationDays(statistics, bundle)
                val chosenPredictor: (DoubleArray) -> Double = when (chosen.modelName) {
                    ModelTrainer.FOREST -> { f -> forest.predict(f) }
                    ModelTrainer.BOOSTING -> { f -> boosting.predict(f) }
                    else -> { f -> linear.predict(f) }
                }
                val futureForecasts = buildChainedForecasts(
                    latestStart = latestStart,
                    initialPreviousLengths = doubleArrayOf(
                        features[0] * 30.0,
                        features[1] * 30.0,
                        features[2] * 30.0
                    ),
                    firstPredictedLength = chosen.predictedCycleLength,
                    periodDurationDays = periodDurationDays,
                    today = today,
                    predictNextLength = chosenPredictor
                )

                val message = when {
                    trained.adaptationMode == ModelAdaptationMode.GLOBAL_PRETRAINED ->
                        "Użyto gotowego modelu globalnego (${bundle?.samplesTotal ?: 0} cykli). Fine-tuning ruszy po dodaniu kolejnych miesiączek."
                    trained.bestModelName == null ->
                        "Za mało danych do podziału train/test. Pokazano prognozę startową regresji."
                    chosen.predictedPeriodDate.isBefore(today) ->
                        "Szacowana data już minęła. Sprawdź kompletność historii."
                    trained.adaptationMode == ModelAdaptationMode.FINE_TUNED -> {
                        val pct = (trained.personalizationWeight * 100.0).roundToInt()
                        "Model globalny dostrojony do Twoich danych (fine-tuning, udział lokalny ~$pct%)."
                    }
                    else -> "Prognoza została obliczona."
                }

                CyclePredictionResult(
                    predictedCycleLength = chosen.predictedCycleLength,
                    predictedPeriodDate = chosen.predictedPeriodDate,
                    latestPeriodStart = latestStart,
                    trainingCycles = trained.trainingCycles,
                    validationMae = if (trained.hasTestSplit) chosen.mae else null,
                    baselineMae = trained.baselineMae,
                    message = message,
                    modelPredictions = outputs,
                    bestModelName = trained.bestModelName,
                    trainSplitCycles = trained.trainSplitCycles,
                    testCycles = trained.testCycles,
                    hasTestSplit = trained.hasTestSplit,
                    historicalCycles = historicalCycles,
                    validationPoints = trained.testPoints,
                    cycleStatistics = statistics,
                    currentFeatures = currentFeaturesSummary,
                    bbtSeries = bbtSeries,
                    bbtFromCurrentCycle = bbtFromCurrentCycle,
                    adaptationMode = trained.adaptationMode,
                    personalizationWeight = trained.personalizationWeight,
                    globalDatasetSamples = bundle?.samplesTotal ?: 0,
                    bbtOvulationAssessment = bbtAssessment,
                    futureForecasts = futureForecasts
                )
            } catch (e: CancellationException) {
                // Anulowanie przez Compose jest prawidłowe; nie ukrywamy go jako błędu ML.
                throw e
            } catch (e: Exception) {
                emptyResult("Błąd predykcji: ${e.localizedMessage}")
            }
        }

    private fun buildPopulationPriorResult(
        bundle: GlobalModelsBundle,
        latestStart: LocalDate,
        today: LocalDate,
        historicalCycles: List<HistoricalCyclePoint>,
        statistics: CycleStatistics,
        temperatures: List<TemperatureEntry>,
        bbtSeries: List<DailyBbtPoint>,
        bbtFromCurrentCycle: Boolean
    ): CyclePredictionResult {
        val priorMean = bundle.populationPriors.meanCycleLength
        val priorStrength = 3.0
        val completedCount = historicalCycles.size

        val estimatedLength = if (completedCount == 0) {
            priorMean
        } else {
            val userSum = historicalCycles.sumOf { it.cycleLengthDays.toDouble() }
            (priorStrength * priorMean + userSum) / (priorStrength + completedCount)
        }.coerceIn(15.0, 60.0)

        val predictedDate = latestStart.plusDays(estimatedLength.roundToLong())
        val personalizationWeight = completedCount / (completedCount + priorStrength)

        // Nawet przy zimnym starcie możemy policzyć detektor BBT dla bieżącego cyklu.
        val baselineEnd = minOf(latestStart.plusDays(6), today)
        val recentStart = maxOf(latestStart, today.minusDays(2))
        val dailyTemps = temperatures
            .filter { it.temperatureCelsius.isFinite() && it.temperatureCelsius in 34.0..40.0 }
            .groupBy { it.measuredAt.toLocalDate() }
            .mapValues { (_, entries) -> entries.minBy { it.measuredAt }.temperatureCelsius }
        val baselineValues = dailyTemps
            .filterKeys { !it.isBefore(latestStart) && !it.isAfter(baselineEnd) }
            .values
        val recentValues = dailyTemps
            .filterKeys { !it.isBefore(recentStart) && !it.isAfter(today) }
            .values
        val baselineAvg = if (baselineValues.size >= 2) baselineValues.average() else null
        val recentAvg = if (recentValues.size >= 2) recentValues.average() else null
        val delta = if (baselineAvg != null && recentAvg != null) recentAvg - baselineAvg else null

        val bbtAssessment = computeBbtOvulationAssessment(
            bundle = bundle,
            recentTemperature = recentAvg,
            temperatureDelta = delta
        )

        val message = if (completedCount == 0) {
            "Prognoza startowa z modelu populacyjnego (${bundle.samplesTotal} cykli). Dodaj kolejne miesiączki, aby uruchomić pełne modele ML i fine-tuning."
        } else {
            "Prognoza populacyjna skorygowana o $completedCount ukończone cykle. Pełne 3 modele ML ruszą od 4. zapisanej miesiączki."
        }

        val periodDurationDays = resolvePeriodDurationDays(statistics, bundle)
        val futureForecasts = buildChainedForecasts(
            latestStart = latestStart,
            initialPreviousLengths = doubleArrayOf(estimatedLength, estimatedLength, estimatedLength),
            firstPredictedLength = estimatedLength,
            periodDurationDays = periodDurationDays,
            today = today,
            predictNextLength = { estimatedLength }
        )

        return CyclePredictionResult(
            predictedCycleLength = estimatedLength,
            predictedPeriodDate = predictedDate,
            latestPeriodStart = latestStart,
            trainingCycles = 0,
            validationMae = null,
            baselineMae = null,
            message = message,
            modelPredictions = emptyList(),
            bestModelName = "Model populacyjny",
            historicalCycles = historicalCycles,
            cycleStatistics = statistics,
            bbtSeries = bbtSeries,
            bbtFromCurrentCycle = bbtFromCurrentCycle,
            adaptationMode = ModelAdaptationMode.POPULATION_PRIOR,
            personalizationWeight = personalizationWeight,
            globalDatasetSamples = bundle.samplesTotal,
            bbtOvulationAssessment = bbtAssessment,
            futureForecasts = futureForecasts
        )
    }

    private fun resolvePeriodDurationDays(
        statistics: CycleStatistics,
        bundle: GlobalModelsBundle?
    ): Int {
        val raw = statistics.averagePeriodDuration?.roundToInt()
            ?: bundle?.populationPriors?.meanMensesLength?.roundToInt()
            ?: 5
        return raw.coerceIn(1, 10)
    }

    companion object {
        /**
         * Buduje wielomiesięczną prognozę łańcuchową (autoregresyjną) bez dodawania
         * fikcyjnych miesiączek do bazy: każdy kolejny krok przesuwa okno [t-3, t-2, t-1]
         * o poprzednio przewidzianą długość i wywołuje wybrany model ML.
         *
         * Gwarantuje co najmniej [futureCyclesTarget] prognoz przypadających od [today] wzwyż
         * (z limitem bezpieczeństwa [maxTotalSteps]).
         */
        fun buildChainedForecasts(
            latestStart: LocalDate,
            initialPreviousLengths: DoubleArray,
            firstPredictedLength: Double,
            periodDurationDays: Int,
            today: LocalDate,
            predictNextLength: (DoubleArray) -> Double,
            futureCyclesTarget: Int = 3,
            maxTotalSteps: Int = 6
        ): List<FutureCycleForecast> {
            require(initialPreviousLengths.size == 3) {
                "Wymagane są dokładnie 3 poprzednie długości cykli."
            }
            val safeDuration = periodDurationDays.coerceIn(1, 10)
            val forecasts = mutableListOf<FutureCycleForecast>()

            var window0 = initialPreviousLengths[0].coerceIn(15.0, 60.0)
            var window1 = initialPreviousLengths[1].coerceIn(15.0, 60.0)
            var window2 = initialPreviousLengths[2].coerceIn(15.0, 60.0)

            var currentCycleStart = latestStart
            var futureCount = 0
            var step = 1

            while (step <= maxTotalSteps && (step == 1 || futureCount < futureCyclesTarget)) {
                val predictedLength = if (step == 1) {
                    firstPredictedLength.coerceIn(15.0, 60.0)
                } else {
                    val shiftedFeatures = doubleArrayOf(
                        window0 / 30.0,
                        window1 / 30.0,
                        window2 / 30.0,
                        14.0 / 30.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0
                    )
                    predictNextLength(shiftedFeatures).coerceIn(15.0, 60.0)
                }

                val predictedStart = currentCycleStart.plusDays(predictedLength.roundToLong())
                val predictedEnd = predictedStart.plusDays((safeDuration - 1).toLong())

                forecasts.add(
                    FutureCycleForecast(
                        stepIndex = step,
                        cycleStart = currentCycleStart,
                        predictedStartDate = predictedStart,
                        predictedEndDate = predictedEnd,
                        predictedCycleLength = predictedLength
                    )
                )

                if (!predictedStart.isBefore(today)) {
                    futureCount++
                }

                window0 = window1
                window1 = window2
                window2 = predictedLength
                currentCycleStart = predictedStart
                step++
            }

            return forecasts
        }
    }

    private fun computeBbtOvulationAssessment(
        bundle: GlobalModelsBundle?,
        recentTemperature: Double?,
        temperatureDelta: Double?
    ): BbtOvulationAssessment? {
        val detector = bundle?.bbtDetector ?: return null
        if (recentTemperature == null || temperatureDelta == null) return null
        return detector.assess(
            recentCentered = recentTemperature - 36.5,
            deltaBbt = temperatureDelta,
            meanLutealPhase = bundle.populationPriors.meanLutealPhase
        )
    }

    private fun buildHistoricalCycles(periods: List<PeriodEntry>): List<HistoricalCyclePoint> {
        val sortedByStart = periods
            .sortedBy { it.startDate }
            .distinctBy { it.startDate.toLocalDate() }

        if (sortedByStart.size < 2) return emptyList()

        val result = mutableListOf<HistoricalCyclePoint>()
        for (i in 0 until sortedByStart.lastIndex) {
            val current = sortedByStart[i]
            val next = sortedByStart[i + 1]
            val start = current.startDate.toLocalDate()
            val nextStart = next.startDate.toLocalDate()
            val length = ChronoUnit.DAYS.between(start, nextStart)
            if (length !in 15L..60L) continue

            val duration = current.endDate?.let { endMillis ->
                val end = endMillis.toLocalDate()
                val days = ChronoUnit.DAYS.between(start, end) + 1
                if (days in 1L..15L) days.toInt() else null
            }

            result.add(
                HistoricalCyclePoint(
                    cycleStart = start,
                    cycleLengthDays = length.toInt(),
                    periodDurationDays = duration
                )
            )
        }
        return result
    }

    private fun buildCycleStatistics(
        historicalCycles: List<HistoricalCyclePoint>,
        periods: List<PeriodEntry>,
        temperatures: List<TemperatureEntry>
    ): CycleStatistics {
        val validTempCount = temperatures.count {
            it.temperatureCelsius.isFinite() && it.temperatureCelsius in 34.0..40.0
        }

        val periodDurations = periods.mapNotNull { entry ->
            val endMillis = entry.endDate ?: return@mapNotNull null
            val start = entry.startDate.toLocalDate()
            val end = endMillis.toLocalDate()
            val days = ChronoUnit.DAYS.between(start, end) + 1
            if (days in 1L..15L) days.toDouble() else null
        }

        val lengths = historicalCycles.map { it.cycleLengthDays }
        if (lengths.isEmpty()) {
            return CycleStatistics(
                completedCycles = 0,
                averagePeriodDuration = periodDurations.takeIf { it.isNotEmpty() }?.average(),
                totalTemperatureCount = validTempCount
            )
        }

        val sorted = lengths.sorted()
        val avg = lengths.average()
        val median = if (sorted.size % 2 == 1) {
            sorted[sorted.size / 2].toDouble()
        } else {
            (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2.0
        }
        val stdDev = if (lengths.size >= 2) {
            sqrt(lengths.map { (it - avg).pow(2) }.average())
        } else {
            0.0
        }

        return CycleStatistics(
            completedCycles = lengths.size,
            averageCycleLength = avg,
            medianCycleLength = median,
            stdDevCycleLength = stdDev,
            minCycleLength = sorted.first(),
            maxCycleLength = sorted.last(),
            averagePeriodDuration = periodDurations.takeIf { it.isNotEmpty() }?.average(),
            totalTemperatureCount = validTempCount
        )
    }

    private fun buildBbtSeries(
        temperatures: List<TemperatureEntry>,
        latestStart: LocalDate?,
        today: LocalDate
    ): Pair<List<DailyBbtPoint>, Boolean> {
        val dailyEarliest = temperatures
            .filter { it.temperatureCelsius.isFinite() && it.temperatureCelsius in 34.0..40.0 }
            .groupBy { it.measuredAt.toLocalDate() }
            .mapValues { (_, entries) -> entries.minBy { it.measuredAt }.temperatureCelsius }
            .toSortedMap()

        if (dailyEarliest.isEmpty()) return emptyList<DailyBbtPoint>() to false

        if (latestStart != null) {
            val currentCyclePoints = dailyEarliest
                .filterKeys { !it.isBefore(latestStart) && !it.isAfter(today) }
                .map { (date, temp) ->
                    val day = (ChronoUnit.DAYS.between(latestStart, date) + 1).toInt()
                    DailyBbtPoint(date = date, cycleDay = day, temperatureCelsius = temp)
                }

            if (currentCyclePoints.size >= 2) {
                return currentCyclePoints to true
            }
        }

        val recentPoints = dailyEarliest.entries
            .toList()
            .takeLast(21)
            .map { (date, temp) ->
                val day = latestStart?.let { start ->
                    val diff = ChronoUnit.DAYS.between(start, date) + 1
                    if (diff in 1L..60L) diff.toInt() else null
                }
                DailyBbtPoint(date = date, cycleDay = day, temperatureCelsius = temp)
            }

        return recentPoints to false
    }

    private fun buildCurrentFeaturesSummary(
        features: DoubleArray,
        latestStart: LocalDate,
        temperatures: List<TemperatureEntry>,
        today: LocalDate
    ): CurrentFeaturesSummary {
        val prevLengths = listOf(
            (features[0] * 30.0).roundToInt(),
            (features[1] * 30.0).roundToInt(),
            (features[2] * 30.0).roundToInt()
        )
        val currentDay = (features[3] * 30.0).roundToInt()
        val hasRecent = features[6] > 0.5
        val hasBaseline = features[7] > 0.5

        val recentTemp = if (hasRecent) features[4] + 36.5 else null
        val tempDelta = if (hasRecent && hasBaseline) features[5] else null
        val baselineTemp = when {
            recentTemp != null && tempDelta != null -> recentTemp - tempDelta
            hasBaseline -> {
                val baselineEnd = minOf(latestStart.plusDays(6), today)
                val dailyValues = temperatures
                    .filter { it.temperatureCelsius.isFinite() && it.temperatureCelsius in 34.0..40.0 }
                    .groupBy { it.measuredAt.toLocalDate() }
                    .filterKeys { !it.isBefore(latestStart) && !it.isAfter(baselineEnd) }
                    .map { (_, entries) -> entries.minBy { it.measuredAt }.temperatureCelsius }
                if (dailyValues.size >= 2) dailyValues.average() else null
            }
            else -> null
        }

        return CurrentFeaturesSummary(
            currentCycleDay = currentDay,
            previousThreeLengths = prevLengths,
            baselineTemperature = baselineTemp,
            recentTemperature = recentTemp,
            temperatureDelta = tempDelta
        )
    }

    private data class TuningMeta(
        val summary: String = "",
        val cvMae: Double? = null,
        val tested: Int = 0,
        val folds: Int = 0,
        val calibrated: Boolean = false
    )

    private fun emptyResult(
        message: String,
        latestStart: LocalDate? = null,
        trainingCycles: Int = 0,
        historicalCycles: List<HistoricalCyclePoint> = emptyList(),
        validationPoints: List<ValidationCyclePoint> = emptyList(),
        cycleStatistics: CycleStatistics = CycleStatistics(),
        bbtSeries: List<DailyBbtPoint> = emptyList(),
        bbtFromCurrentCycle: Boolean = false,
        globalDatasetSamples: Int = 0
    ): CyclePredictionResult = CyclePredictionResult(
        predictedCycleLength = null,
        predictedPeriodDate = null,
        latestPeriodStart = latestStart,
        trainingCycles = trainingCycles,
        validationMae = null,
        baselineMae = null,
        message = message,
        historicalCycles = historicalCycles,
        validationPoints = validationPoints,
        cycleStatistics = cycleStatistics,
        bbtSeries = bbtSeries,
        bbtFromCurrentCycle = bbtFromCurrentCycle,
        globalDatasetSamples = globalDatasetSamples
    )
}
